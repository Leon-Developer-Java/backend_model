"""Write a review manifest only; execution requires a separate user-approved task."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dotenv import dotenv_values
from cleanup_plan import retention_inventory
from runtime_paths import ModelRuntimePaths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--service-cwd", required=True, type=Path)
    parser.add_argument("--service-dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    directory = args.service_dir or Path(__file__).resolve().parents[1]
    values = {**dotenv_values(directory / ".env"), **os.environ}
    paths = ModelRuntimePaths.from_environment(values, service_cwd=args.service_cwd, service_dir=directory)
    report = retention_inventory(paths,
        input_days=int(values.get("ICING_INPUT_RETENTION_DAYS", "14")),
        record_days=int(values.get("ICING_RESULT_RETENTION_DAYS", "30")))
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        destination = args.output.resolve()
        if any(destination == root or root in destination.parents for root in [paths.task_root, paths.output_root]):
            parser.error("Manifest must be outside task and result directories")
        descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(descriptor, "w") as stream:
            stream.write(text)
    else:
        print(text, end="")
    return 2 if report["status"] == "blocked" else 0


if __name__ == "__main__":
    raise SystemExit(main())
