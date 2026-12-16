"""Small SSH entry point. Standard library only, except in the model subprocess."""

import fcntl
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from time import time

from config import model_paths, read_settings
from registry import MODELS, validate_window


ROOT = Path(__file__).resolve().parent
JOBS = ROOT / "jobs"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def update_status(job, status, **fields):
    write_json(job / "status.json", {"job_id": job.name, "status": status, "updated": time(), **fields})


def gpu_settings():
    settings = read_settings()
    gpu = str(settings.get("gpu", 1))
    timeout = int(settings.get("timeout_seconds", 900))
    if not gpu.isdecimal() or not 30 <= timeout <= 3600:
        raise ValueError("invalid worker settings")
    return gpu, timeout


def validate_request(request):
    if not isinstance(request["job_id"], str) or not re.fullmatch("[0-9a-f]{32}", request["job_id"]):
        raise ValueError("invalid job id")
    if type(request["cutoff"]) is not int:
        raise ValueError("invalid observation cutoff")
    validate_window(request["model"], request["case_id"], request["cutoff"])
    threshold = request["threshold_dbz"]
    if type(threshold) not in (int, float) or not math.isfinite(threshold) or not 0 < threshold <= 80:
        raise ValueError("invalid dBZ threshold")


def get_status(job):
    status_file = job / "status.json"
    if not status_file.is_file():
        return {"status": "missing", "job_id": job.name}
    status = read_json(status_file)
    if status["status"] == "succeeded":
        status["result"] = read_json(job / "result.json")
    if status["status"] in {"queued", "running"}:
        pid_file = job / "pid.json"
        if pid_file.exists():
            process = read_json(pid_file)
            try:
                current_token = Path(f"/proc/{process['pid']}/stat").read_text().rsplit(")", 1)[1].split()[19]
            except FileNotFoundError:
                current_token = None
            if current_token != process["token"]:
                terminal = read_json(status_file)
                if terminal["status"] == "succeeded":
                    terminal["result"] = read_json(job / "result.json")
                if terminal["status"] in {"succeeded", "failed"}:
                    return terminal
                return {"status": "failed", "job_id": job.name, "error": "worker_stopped"}
    return status


def submit(request):
    validate_request(request)
    JOBS.mkdir(mode=0o700, exist_ok=True)
    job = JOBS / request["job_id"]
    with (JOBS / "submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (job / "request.json").exists() and read_json(job / "request.json") != request:
            raise ValueError("job id already used with different parameters")
        if (job / "pid.json").exists():
            return get_status(job)
        job.mkdir(mode=0o700, exist_ok=True)
        write_json(job / "request.json", request)
        update_status(job, "queued")
        try:
            with (job / "worker.log").open("ab") as log:
                process = subprocess.Popen(
                    [sys.executable, "-Bu", str(Path(__file__).resolve()), "run", job.name],
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    cwd=ROOT,
                )
            token = Path(f"/proc/{process.pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
            write_json(job / "pid.json", {"pid": process.pid, "token": token})
        except (OSError, IndexError):
            update_status(job, "failed", error="worker_start")
            raise
        return get_status(job)


def run(job):
    request = read_json(job / "request.json")
    validate_request(request)
    with (JOBS / "gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (job / "result.json").exists():
            update_status(job, "succeeded")
            return
        try:
            device, timeout = gpu_settings()
            update_status(job, "running")
            python = str(model_paths(request["model"])["python"])
            env = {
                **os.environ,
                "PATH": f"{Path(python).parent}:{os.environ['PATH']}",
                "CUDA_VISIBLE_DEVICES": device,
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
            }
            subprocess.run(
                [
                    python, "-Bu", str(ROOT / "infer.py"), request["model"], request["case_id"],
                    str(request["cutoff"]), str(request["threshold_dbz"]), str(job),
                ],
                env=env, check=True, timeout=timeout,
            )
            update_status(job, "succeeded")
        except subprocess.TimeoutExpired:
            update_status(job, "failed", error="inference_timeout")
        except Exception:
            update_status(job, "failed", error="inference_failed")
            raise


def main():
    os.umask(0o077)
    if len(sys.argv) == 3 and sys.argv[1] == "run" and re.fullmatch("[0-9a-f]{32}", sys.argv[2]):
        run(JOBS / sys.argv[2])
        return
    request = json.load(sys.stdin)
    operation = request.pop("operation")
    if operation == "submit":
        response = submit(request)
    elif operation == "status" and re.fullmatch("[0-9a-f]{32}", request["job_id"]):
        response = get_status(JOBS / request["job_id"])
    elif operation == "health":
        gpu, timeout = gpu_settings()
        available = {}
        for name in MODELS:
            try:
                paths = model_paths(name)
                available[name] = all(path.exists() for path in paths.values())
            except ValueError:
                available[name] = False
        response = {
            "status": "ready" if all(available.values()) else "configuration_required",
            "gpu": gpu, "timeout": timeout, "model_available": available,
            "models": list(MODELS),
        }
    else:
        raise ValueError("invalid operation")
    print(json.dumps(response, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
