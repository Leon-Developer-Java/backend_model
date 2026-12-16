"""Compare a completed first-window forecast with the archived inference path."""

import argparse
import json
from pathlib import Path
import sys

from config import model_paths
from infer import load_msdimnet, predict_msdimnet
from registry import MODELS


def cikm_reference(torch):
    model = "forecast_cikm_dbz"
    paths = model_paths(model)
    sys.path.insert(0, str(paths["code"]))
    from datasets.dataset_cikm import CIKM

    dataset = CIKM(paths["data"], split="test", img_size=128)
    try:
        inputs = dataset[0][None, :MODELS[model]["history"]]
    finally:
        dataset.close()
    predictor = load_msdimnet(MODELS[model], torch, paths)
    return predict_msdimnet(predictor, inputs, torch)


def work2_reference(torch):
    paths = model_paths("forecast_njucpol_dualpol")
    sys.path.insert(0, str(paths["code"]))
    from evaluation.evaluate_simvp import configure_fp32
    from training.dataset import NJUCPOLTaskDataset
    from training.train_simvp import model_from_config

    configure_fp32()
    checkpoint = torch.load(paths["weights"], map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    dataset = NJUCPOLTaskDataset(paths["data"], "test", **config["task"])
    try:
        items = [dataset[i] for i in range(4)]
        if items[0]["event_name"] != "data_dir_216" or items[0]["start_index"] != 0:
            raise ValueError("unexpected first Work2 case")
        predictor = model_from_config(config).cuda().float().eval()
        predictor.load_state_dict(checkpoint["model"], strict=True)
        inputs = torch.stack([item["inputs"] for item in items]).cuda()
        with torch.inference_mode(), torch.autocast("cuda", enabled=False):
            return dataset.inverse_transform_targets(predictor(inputs))[0, :, 0].cpu().numpy()
    finally:
        dataset.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("cikm", "work2"))
    parser.add_argument("artifact", type=Path)
    args = parser.parse_args()
    import numpy as np
    import torch

    expected = cikm_reference(torch) if args.model == "cikm" else work2_reference(torch)
    with np.load(args.artifact, allow_pickle=False) as archive:
        actual = archive["prediction"]
    atol = 1e-6 if args.model == "cikm" else 1e-4
    print(json.dumps({"model": args.model, "shape": actual.shape, "max_abs_error": float(np.max(np.abs(expected - actual)))}))
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=atol)


if __name__ == "__main__":
    main()
