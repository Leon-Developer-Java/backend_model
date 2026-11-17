"""Check that the CI guard protects unrelated files and blocks network calls."""
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("operation", ["write", "delete", "network"])
def test_ci_guard_denies_operations_outside_the_test_scope(tmp_path, operation):
    project = tmp_path / "isolated-checkout"
    scratch = tmp_path / "isolated-scratch"
    project.mkdir()
    scratch.mkdir()
    original = tmp_path / "unrelated-history.nc"
    original.write_bytes(b"original-history-must-remain")
    guard = Path(__file__).resolve().parents[1] / ".ci"
    environment = {**os.environ, "PYTHONPATH": str(guard),
                   "MODEL_TEST_PROJECT_ROOT": str(project), "MODEL_TEST_TEMP_ROOT": str(scratch),
                   "PYTHONDONTWRITEBYTECODE": "1"}
    operations = {
        "write": "original.write_bytes(b'overwritten')",
        "delete": "original.unlink()",
        "network": "socket.socket().connect(('127.0.0.1', 9))",
    }
    script = "import pathlib,socket; original=pathlib.Path(" + repr(str(original)) + "); " + operations[operation]
    process = subprocess.run([sys.executable, "-B", "-c", script], cwd=project,
                             env=environment, capture_output=True, text=True, timeout=20)
    assert process.returncode != 0 and "MODEL_TEST_ISOLATION" in process.stderr
    assert original.read_bytes() == b"original-history-must-remain"
