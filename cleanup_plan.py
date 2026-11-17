"""Read-only retention inventory. No deletion or approval execution entry point."""
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import stat

from runtime_paths import ModelRuntimePaths

FINAL_STATES = {"succeeded", "failed", "cancelled"}
RUN_ID = re.compile(r"run_[0-9a-f]{32}\Z")


class CleanupApprovalRequired(PermissionError):
    pass


def _checked(path: Path, *, directory: bool):
    # Do not follow a symlink in the target or any of its existing ancestors.
    for item in [*reversed(path.parents), path]:
        if item.is_symlink():
            raise ValueError(f"Symbolic link requires separate review: {item}")
    info = path.lstat()
    if info.st_uid != os.getuid():
        raise ValueError(f"Unexpected file owner: {path}")
    valid = stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode)
    if not valid:
        raise ValueError(f"Unexpected file type: {path}")
    return info


def _json(path: Path):
    before = _checked(path, directory=False)
    raw = path.read_bytes()
    after = path.lstat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError(f"File changed during inspection: {path}")
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError(f"Expected object: {path}")
    return value


def _files(path: Path):
    root_info = _checked(path, directory=True)
    directories = [(path, root_info)]
    entries = []
    for current, dirs, files in os.walk(path, followlinks=False):
        for name in dirs:
            item = Path(current) / name
            directories.append((item, _checked(item, directory=True)))
        for name in files:
            item = Path(current) / name
            before = _checked(item, directory=False)
            if before.st_nlink != 1:
                raise ValueError(f"Shared hard-linked file requires separate review: {item}")
            digest = hashlib.sha256()
            with item.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            after = item.lstat()
            if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
                raise ValueError(f"File changed during inspection: {item}")
            entries.append({"path": str(item), "device": before.st_dev, "inode": before.st_ino, "bytes": before.st_size, "mtime_ns": before.st_mtime_ns, "sha256": digest.hexdigest()})
    for directory, before in directories:
        after = _checked(directory, directory=True)
        if (before.st_dev, before.st_ino, before.st_mtime_ns) != (after.st_dev, after.st_ino, after.st_mtime_ns):
            raise ValueError(f"Directory changed during inspection: {directory}")
    return sorted(entries, key=lambda item: item["path"])


def retention_inventory(paths: ModelRuntimePaths, *, input_days: int = 14, record_days: int = 30, now: datetime | None = None):
    """List exact, bound historical targets, retaining all files and records."""
    if type(input_days) is not int or type(record_days) is not int or not 1 <= input_days <= record_days:
        raise ValueError("Invalid retention thresholds")
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        raise ValueError("Inspection time must include a timezone")
    result = {"schema": "model-retention-review-1", "created_at": current.isoformat(),
              "service_cwd": str(paths.service_cwd), "task_root": str(paths.task_root), "output_root": str(paths.output_root),
              "input_days": input_days, "record_days": record_days,
              "confirmation_required": True, "execution_enabled": False,
              "tasks_seen": 0, "active_tasks": [], "candidates": [], "blocked": []}
    roots = [paths.task_root, paths.output_root]
    try:
        for root in roots:
            _checked(root, directory=True)
        if roots[0] == roots[1] or roots[0] in roots[1].parents or roots[1] in roots[0].parents:
            raise ValueError("Task and output roots overlap")
    except (OSError, ValueError) as exc:
        result["blocked"].append({"reason": str(exc)})
    if not result["blocked"]:
        known = set()
        references = []
        for directory in sorted(paths.task_root.iterdir()):
            try:
                _checked(directory, directory=True)
                if not RUN_ID.fullmatch(directory.name):
                    raise ValueError("Unknown task directory identity")
                record = _json(directory / "task.json")
                if record.get("run_id") != directory.name:
                    raise ValueError("Task record/directory identity mismatch")
                known.add(directory.name)
                result["tasks_seen"] += 1
                for field in ["input_dir", "result_dir"]:
                    raw = record.get(field)
                    if raw:
                        linked = Path(raw)
                        if not linked.is_absolute():
                            linked = paths.service_cwd / linked
                        references.append((directory.name, linked.resolve()))
                status = record.get("status")
                if status in {"queued", "running", "cancelling"}:
                    result["active_tasks"].append(directory.name)
                    continue
                if status not in FINAL_STATES:
                    raise ValueError("Unknown task status")
                if record.get("model_id") != "icing_prediction":
                    continue
                # A submitted timestamp is not evidence that the task completed.
                completed = datetime.fromisoformat(str(record["finished_at"]).replace("Z", "+00:00"))
                if completed.tzinfo is None or completed > current:
                    raise ValueError("Unverified completion time")
                targets = []
                if completed <= current - timedelta(days=record_days):
                    raw_input = record.get("input_dir")
                    if raw_input:
                        linked = Path(raw_input)
                        if not linked.is_absolute():
                            linked = paths.service_cwd / linked
                        if linked != directory / "inputs":
                            raise ValueError("Task has an input binding outside its own input directory")
                    targets.append(("task_record_and_inputs", directory))
                    expected = paths.output_root / directory.name
                    raw_result = record.get("result_dir")
                    if raw_result:
                        linked = Path(raw_result)
                        if not linked.is_absolute():
                            linked = paths.service_cwd / linked
                        if linked != expected:
                            raise ValueError("Result directory is not bound to the same task")
                        meta = _json(expected / "meta.json")
                        if meta.get("model_id") != record["model_id"]:
                            raise ValueError("Result model identity mismatch")
                        targets.append(("task_results", expected))
                    elif expected.exists():
                        raise ValueError("Results lack a recorded task binding")
                elif completed <= current - timedelta(days=input_days):
                    expected = directory / "inputs"
                    raw_input = record.get("input_dir")
                    if raw_input:
                        linked = Path(raw_input)
                        if not linked.is_absolute():
                            linked = paths.service_cwd / linked
                        if linked != expected:
                            raise ValueError("Input directory is not bound to the same task")
                        if expected.exists():
                            targets.append(("task_inputs_only", expected))
                planned = []
                for kind, path in targets:
                    info = _checked(path, directory=True)
                    files = _files(path)
                    planned.append({"kind": kind, "path": str(path), "device": info.st_dev, "inode": info.st_ino,
                                    "file_count": len(files), "bytes": sum(item["bytes"] for item in files), "files": files})
                if planned:
                    result["candidates"].append({"run_id": directory.name, "status": status, "finished_at": completed.isoformat(), "targets": planned})
            except (OSError, ValueError, KeyError, TypeError) as exc:
                result["blocked"].append({"path": str(directory), "reason": str(exc)})
        for directory in sorted(paths.output_root.iterdir()):
            if directory.name not in known:
                result["blocked"].append({"path": str(directory), "reason": "Output has no verified task record; retain it"})
        unshared = []
        for candidate in result["candidates"]:
            targets = [Path(target["path"]) for target in candidate["targets"]]
            shared = [(owner, reference) for owner, reference in references
                      if owner != candidate["run_id"] and any(
                          reference == target or target in reference.parents or reference in target.parents
                          for target in targets)]
            if shared:
                result["blocked"].append({"path": str(paths.task_root / candidate["run_id"]),
                                          "reason": "Another task references this candidate; retain all targets"})
            else:
                unshared.append(candidate)
        result["candidates"] = unshared
    result["status"] = "blocked" if result["blocked"] or result["active_tasks"] else "requires_user_review"
    result["total_files"] = sum(target["file_count"] for item in result["candidates"] for target in item["targets"])
    result["total_bytes"] = sum(target["bytes"] for item in result["candidates"] for target in item["targets"])
    encoded = json.dumps(result, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    result["manifest_sha256"] = hashlib.sha256(encoded).hexdigest()
    return result
