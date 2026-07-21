"""Run a downloaded GFS sample through the uploaded-forecast icing workflow."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


BACKEND_MODEL_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_MODEL_DIR))

from services.icing_prediction import IcingPredictionService


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample_dir", type=Path)
    parser.add_argument("--run-name", required=True)
    args = parser.parse_args()

    sample_dir = args.sample_dir.resolve()
    inputs = sorted(sample_dir.glob("*.grib2"))
    if len(inputs) < 2:
        raise SystemExit("样例目录至少需要两个 .grib2 文件。")
    combined = sample_dir / f"{sample_dir.name}.grib2"
    if not combined.exists():
        with combined.open("xb") as output:
            for source in inputs:
                output.write(source.read_bytes())

    result_path, metadata = IcingPredictionService().run_task(
        data_dir=sample_dir,
        task_spec={"source": "uploaded_gfs", "input_file": combined.name},
        run_name=args.run_name,
    )
    print(json.dumps({"result_path": str(result_path), "statistics": metadata["statistics"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
