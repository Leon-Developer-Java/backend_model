"""Pure validation of a verified service identity against the live path contract."""
from pathlib import Path

from runtime_paths import ModelRuntimePaths


def validate_model_maintenance(identity: dict, paths: ModelRuntimePaths, health: dict, inventory: dict) -> None:
    if identity.get("service") != "model" or Path(identity.get("cwd", "")) != paths.service_cwd:
        raise RuntimeError("Runtime paths do not use the verified service cwd")
    if health.get("retention_cleanup") != "user-confirmed-only":
        raise RuntimeError("Service has not disabled automatic cleanup; maintenance refused")
    if health.get("runtime_path_fingerprint") != paths.fingerprint():
        raise RuntimeError("Live service and maintenance probe disagree about data paths")
    if health.get("activity_schema") != "model-local-activity-1":
        raise RuntimeError("Unknown model activity contract")
    for field in ["active_task_count", "queue_size"]:
        if type(health.get(field)) is not int or health[field] != 0:
            raise RuntimeError("Model activity is active or uncertain")
    if inventory.get("status") != "requires_user_review" or inventory.get("execution_enabled") is not False:
        raise RuntimeError("Data inventory is incomplete or unsafe")
    if inventory.get("task_root") != str(paths.task_root) or inventory.get("output_root") != str(paths.output_root):
        raise RuntimeError("Inventory belongs to different runtime roots")
