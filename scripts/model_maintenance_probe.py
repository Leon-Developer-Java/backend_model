"""Read-only maintenance gate; requires managed identity plus live safety proof."""
import json
import os
from pathlib import Path
import sys
import urllib.request

SERVICE_DIR = Path(__file__).resolve().parents[1]
WORKSPACE = SERVICE_DIR.parent
sys.path.insert(0, str(SERVICE_DIR))
sys.path.insert(0, str(WORKSPACE / "scripts"))
from dotenv import dotenv_values
from cleanup_plan import retention_inventory
from runtime_paths import ModelRuntimePaths
from maintenance_safety import validate_model_maintenance


def main():
    # Missing lifecycle support fails closed; no guessed cwd fallback.
    import service_lifecycle as lifecycle
    identity = lifecycle.verified(WORKSPACE, "model")
    if identity is None:
        raise RuntimeError("No verified running model identity")
    lifecycle.ready(WORKSPACE, "model")
    identity = {**identity, "service": "model"}
    values = {**dotenv_values(SERVICE_DIR / ".env"), **os.environ}
    paths = ModelRuntimePaths.from_environment(values, service_cwd=Path(identity["cwd"]), service_dir=SERVICE_DIR)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open("http://127.0.0.1:8006/api/health", timeout=5) as response:
        envelope = json.load(response)
    if envelope.get("code") != 0:
        raise RuntimeError("Model health rejected")
    inventory = retention_inventory(paths,
        input_days=int(values.get("ICING_INPUT_RETENTION_DAYS", "14")),
        record_days=int(values.get("ICING_RESULT_RETENTION_DAYS", "30")))
    validate_model_maintenance(identity, paths, envelope["data"], inventory)
    after = lifecycle.verified(WORKSPACE, "model")
    if after is None or not lifecycle.same_process(identity, after):
        raise RuntimeError("Service identity changed during inspection")
    lifecycle.ready(WORKSPACE, "model")
    print(json.dumps({"schema": "model-maintenance-gate-1", "passed": True,
                      "runtime_path_fingerprint": paths.fingerprint(), "inventory": inventory}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
