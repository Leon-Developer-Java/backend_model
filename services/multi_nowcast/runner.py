"""Run the supplied research inference entry point locally or on its existing SSH worker."""

import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
from time import monotonic, sleep

from model_packages.multi_nowcast import config


def _local_inference(request, output_dir):
    settings = config.read_settings()
    paths = config.model_paths(request["model"], settings)
    missing = [k for k, path in paths.items() if not path.exists()]
    if missing:
        raise ValueError(f"回放模型缺失配置文件或目录：{', '.join(missing)}。")
    device = str(settings.get("gpu", 0))
    timeout = int(settings.get("timeout_seconds", 900))
    if not device.isdecimal() or not 30 <= timeout <= 3600:
        raise ValueError("GPU 编号或任务超时配置错误。")
    command = [
        str(paths["python"]), "-Bu", str(Path(config.__file__).with_name("infer.py")),
        request["model"], request["case_id"], str(request["cutoff"]),
        str(request["threshold_dbz"]), str(output_dir),
    ]
    subprocess.run(
        command, timeout=timeout, check=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": device,
             "PATH": str(paths["python"].parent) + os.pathsep + os.environ.get("PATH", "")},
    )
    return json.loads((output_dir / "result.json").read_text(encoding="utf-8"))


def _remote_inference(host, worker, request, output_dir):
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*@[a-zA-Z0-9][a-zA-Z0-9_.-]*", host):
        raise ValueError("NOWCAST_SSH_HOST 需要配置为 user@host。")
    if not re.fullmatch(r"/[a-zA-Z0-9_./-]+\.py", worker):
        raise ValueError("NOWCAST_WORKER_PATH 需要指定 Linux 上 dispatch.py 的绝对路径。")
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
           "-o", "UpdateHostKeys=no", "-o", "ConnectTimeout=7", host]
    job_id = request["job_id"]
    payload = {"operation": "submit", **request}
    deadline = monotonic() + 900
    while monotonic() < deadline:
        response = subprocess.run(
            [*ssh, "python3", "-B", worker], input=json.dumps(payload).encode("ascii"),
            capture_output=True, check=True, timeout=15,
        )
        status = json.loads(response.stdout.decode("utf-8"))
        if status.get("job_id") != job_id:
            raise ValueError("远程推理任务编号不符。")
        if status["status"] == "succeeded":
            remote_file = PurePosixPath(worker).parent / "jobs" / job_id / "forecast.npz"
            with (output_dir / "forecast.npz").open("wb") as destination:
                subprocess.run([*ssh, "cat", str(remote_file)], stdin=subprocess.DEVNULL,
                               stdout=destination, check=True, timeout=60)
            return status["result"]
        if status["status"] not in {"queued", "running"}:
            raise ValueError("远程回放任务失败，请核查 Worker、模型版本、GPU 和 HDF5 数据。")
        sleep(3)
        payload = {"operation": "status", "job_id": job_id}
    raise ValueError("等待远程回放任务超时，请检查 Worker 任务状态。")


def run_inference(request, output_dir):
    host = os.getenv("NOWCAST_SSH_HOST", "")
    worker = os.getenv("NOWCAST_WORKER_PATH", "")
    try:
        if host or worker:
            return _remote_inference(host, worker, request, output_dir)
        if not config.read_settings():
            raise ValueError(
                "缺少科研回放模型。请配置 MULTI_NOWCAST_SETTINGS 指向本地模型、权重和专用 HDF5，"
                "或配置 NOWCAST_SSH_HOST 与 NOWCAST_WORKER_PATH 连接已部署的 GPU Worker。"
            )
        return _local_inference(request, output_dir)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
        raise ValueError("回放推理失败，请检查 GPU、模型环境或 Worker 连接与任务日志。") from exc
