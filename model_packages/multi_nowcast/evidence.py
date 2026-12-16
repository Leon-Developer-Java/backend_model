import numpy as np


def summarize_frame(field, mask, threshold):
    valid = mask & np.isfinite(field)
    strong = valid & (field > 0) & (field >= threshold) if threshold is not None else None
    values = field[valid]
    region = None
    if strong is not None and strong.any():
        h, w = field.shape
        regions = (
            ("网格左上", strong[: h // 2, : w // 2]),
            ("网格右上", strong[: h // 2, w // 2 :]),
            ("网格左下", strong[h // 2 :, : w // 2]),
            ("网格右下", strong[h // 2 :, w // 2 :]),
        )
        region = max(regions, key=lambda item: np.count_nonzero(item[1]))[0]
    return {
        "valid_pixels": int(values.size),
        "peak": float(values.max()) if values.size else None,
        "coverage": float(strong.sum() / values.size) if values.size and strong is not None else None,
        "region": region,
    }


def build_evidence(prediction, observed, mask, cutoff, threshold):
    observation = summarize_frame(observed, mask, threshold)
    frames = [
        {
            "lead": lead,
            "target_frame": cutoff + lead,
            **summarize_frame(field, mask, threshold),
        }
        for lead, field in enumerate(prediction, start=1)
    ]
    return {"observation": observation, "frames": frames, "threshold": threshold}
