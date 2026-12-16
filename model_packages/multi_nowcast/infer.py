"""Run one registered model inside its original Python environment."""

import argparse
import json
import math
import os
from pathlib import Path
import sys
from time import monotonic

from config import model_paths
from registry import validate_window


def progress(step):
    print(f"{monotonic():.2f} {step}", flush=True)


def load_msdimnet(model, torch, paths):
    sys.path.insert(0, str(paths["code"]))
    from datasets.dataset_cikm import PIXEL_SCALE
    from models.ms_dimnet import get_model

    progress("loading MS_DIMNet weights")
    checkpoint = torch.load(paths["weights"], map_location="cpu", weights_only=True)
    config = checkpoint["args"]
    expected = ("cikm", 1, 128, model["history"], model["horizon"], "fp16")
    actual = tuple(config[key] for key in ("dataset", "img_channel", "img_size", "frames_in", "frames_out", "mixed_precision"))
    if actual != expected or checkpoint["step"] != 26640:
        raise ValueError("MS_DIMNet 权重与冻结评估配置不匹配")
    predictor = get_model(
        in_shape=(1, 128, 128), T_in=model["history"], T_out=model["horizon"],
        hidden_dims=config["hidden_dims"], history_len=config["history_len"],
        attn_pool_size=config["attn_pool_size"], pixel_scale=PIXEL_SCALE,
    )
    predictor.load_state_dict(checkpoint["ema"], strict=True)
    return predictor.cuda().eval()


def predict_msdimnet(predictor, inputs, torch):
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
        prediction, _ = predictor.predict(inputs.cuda(), compute_loss=False)
    # Native preprocessing pads 13 pixels before and 14 after the 101-pixel grid.
    return prediction[0, :, 0, 13:114, 13:114].float().cpu().numpy()


def forecast_cikm(case, model, cutoff, torch, np, paths):
    import h5py

    sys.path.insert(0, str(paths["code"]))
    from datasets.dataset_cikm import center_pad_crop

    history = model["history"]
    with h5py.File(paths["data"], "r") as h5:
        sample = h5["test"][case["source"]]
        if sample.shape != (case["frames"], 101, 101) or sample.dtype != np.uint8:
            raise ValueError("RadarCIKM 样本网格或编码与权重不兼容")
        raw = sample[cutoff - history:cutoff].astype(np.float32) / np.float32(255)
        initial = raw if cutoff == history else sample[:history].astype(np.float32) / np.float32(255)
    positive = initial[initial > 0]
    threshold = float(np.percentile(positive, 95)) if positive.size else None
    inputs = center_pad_crop(torch.from_numpy(raw), 128)[None, :, None]
    predictor = load_msdimnet(model, torch, paths)
    progress("forecasting MS_DIMNet")
    return predict_msdimnet(predictor, inputs, torch), raw[-1], np.ones((101, 101), dtype=bool), threshold


def forecast_work2(case, model, cutoff, threshold_dbz, torch, np, paths):
    sys.path.insert(0, str(paths["code"]))
    from evaluation.evaluate_simvp import configure_fp32
    from training.dataset import NJUCPOLTaskDataset
    from training.train_simvp import model_from_config
    from training import train_simvp

    configure_fp32()
    dataset = NJUCPOLTaskDataset(paths["data"], "test", model["channels"], ["dBZ"])
    try:
        end = case["start"] + cutoff
        start = end - model["history"]
        event_id = dataset.event_names.index(case["source"])
        is_test_window = np.any((dataset.event_indices == event_id) & (dataset.start_indices == start))
        if not is_test_window or dataset.input_len != model["history"]:
            raise ValueError("Work2 滑窗与冻结测试集不匹配")
        group = dataset._ensure_open()["events"][case["source"]]
        raw = group["frames"][start:end, dataset.input_indices]
        mask = group["finite_mask"][start:end, dataset.input_indices].astype(bool)
        if raw.shape != (model["history"], 3, 256, 256) or not mask.any(axis=(2, 3)).all():
            raise ValueError("Work2 观测不完整，至少一帧缺少必需变量")
        inputs = (raw - dataset.input_mean) / dataset.input_std
        inputs = np.where(mask, inputs, 0).astype(np.float32)
        progress("loading Work2 weights")
        checkpoint = torch.load(paths["weights"], map_location="cpu", weights_only=False)
        config = checkpoint["config"]
        if (
            checkpoint["checkpoint_role"] != "best" or checkpoint["epoch"] + 1 != 25
            or config["task"] != {"input_channels": model["channels"], "target_channels": ["dBZ"]}
        ):
            raise ValueError("Work2 权重或通道与冻结清单不匹配")
        predictor = model_from_config(config).cuda().float().eval()
        predictor.load_state_dict(checkpoint["model"], strict=True)
        batch = torch.from_numpy(inputs[None]).cuda()
        forecast = getattr(train_simvp, "forecast", None)
        progress("forecasting Work2")
        with torch.inference_mode(), torch.autocast("cuda", enabled=False):
            output = predictor(batch) if forecast is None else forecast(predictor, batch, torch.from_numpy(mask[None]))
            predicted = dataset.inverse_transform_targets(output)[0, :, 0].cpu().numpy()
        return predicted, raw[-1, 0], mask[-1, 0], threshold_dbz
    finally:
        dataset.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("case")
    parser.add_argument("cutoff", type=int)
    parser.add_argument("threshold", type=float)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    case, model = validate_window(args.model, args.case, args.cutoff)
    paths = model_paths(args.model)
    if not math.isfinite(args.threshold):
        raise ValueError("invalid threshold")
    started = monotonic()
    progress("importing PyTorch")
    import torch
    import numpy as np
    from evidence import build_evidence

    progress("checking CUDA")
    if not torch.cuda.is_available():
        raise RuntimeError("远程 CUDA 不可用")
    if args.model == "forecast_cikm_dbz":
        result = forecast_cikm(case, model, args.cutoff, torch, np, paths)
    else:
        result = forecast_work2(case, model, args.cutoff, args.threshold, torch, np, paths)
    predicted, observed, mask, threshold = result
    if predicted.shape != (model["horizon"], *observed.shape):
        raise ValueError("预测张量形状与模型契约不符")
    artifact = args.output / "forecast.npz"
    np.savez_compressed(artifact, prediction=predicted, latest_observation=observed, valid_mask=mask)
    payload = {
        "model": args.model,
        "case_id": args.case,
        "cutoff": args.cutoff,
        "horizon": model["horizon"],
        "version": model["version"],
        "unit": model["unit"],
        "elapsed_seconds": round(monotonic() - started, 3),
        "artifact": artifact.name,
        **build_evidence(predicted, observed, mask, args.cutoff, threshold),
    }
    temporary = args.output / "result.tmp"
    temporary.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(temporary, args.output / "result.json")


if __name__ == "__main__":
    main()
