"""Run the agreed 25-frame radar evaluation without starting the HTTP API."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from services.precipitation_nowcasting import NowcastService, NowcastSettings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run AlphaPre on five input frames and evaluate against the following twenty frames."
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--start", default="20250601131200")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default=None)
    parser.add_argument("--precision", choices=["fp32", "fp16"], default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = NowcastSettings.from_env()
    if args.device:
        settings = replace(settings, device=args.device)
    if args.precision:
        settings = replace(settings, precision=args.precision)

    service = NowcastService(settings)
    run_dir, result = service.run_fixed_evaluation(
        data_dir=args.data_dir,
        start_timestamp=args.start,
        run_name=args.run_name,
    )
    print(json.dumps({
        "run_dir": str(run_dir),
        "model_id": result["model_id"],
        "architecture": result["architecture"],
        "device": result["device"],
        "inference_seconds": result["inference_seconds"],
        "metrics_summary": result["metrics_summary"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
