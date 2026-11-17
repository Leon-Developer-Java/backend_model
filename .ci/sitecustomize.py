"""Contain test file writes and prohibit network connections in Python tests."""
import os
from pathlib import Path
import socket
import stat
import sys


def _required_directory(name):
    value = os.environ.get(name)
    if not value or not Path(value).is_absolute():
        raise SystemExit(f"MODEL_TEST_ISOLATION: {name} must identify an absolute isolated directory")
    return Path(value).resolve()


PROJECT = _required_directory("MODEL_TEST_PROJECT_ROOT")
TEMPORARY = _required_directory("MODEL_TEST_TEMP_ROOT")


def _allowed(value):
    if isinstance(value, int):
        return True
    path = Path(os.fsdecode(value)).resolve()
    # Pytest uses the null device for disabled log output; it stores no data.
    if path == Path(os.devnull) and stat.S_ISCHR(path.stat().st_mode):
        return True
    return any(path == root or root in path.parents for root in [PROJECT, TEMPORARY])


def _protect_path(value):
    if value is not None and not _allowed(value):
        raise PermissionError("MODEL_TEST_ISOLATION: write outside isolated roots denied")


def _audit(event, arguments):
    if event == "open":
        path, _, flags = arguments
        if (flags or 0) & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC):
            _protect_path(path)
    elif event in {"os.remove", "os.rmdir", "os.mkdir", "os.chmod", "os.utime"}:
        _protect_path(arguments[0])
    elif event in {"os.rename", "os.link", "os.symlink"}:
        _protect_path(arguments[0])
        _protect_path(arguments[1])
    elif event == "sqlite3.connect" and arguments[0] != ":memory:":
        _protect_path(arguments[0])


sys.addaudithook(_audit)
_connect = socket.socket.connect


def _offline_connect(connection, address):
    if connection.family in {socket.AF_INET, socket.AF_INET6}:
        raise PermissionError("MODEL_TEST_ISOLATION: network connection denied")
    return _connect(connection, address)


socket.socket.connect = _offline_connect
