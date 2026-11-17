"""Historical files are retained until an explicitly reviewed maintenance task."""
import asyncio
import hashlib
import importlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import HTTPException, UploadFile

from cleanup_plan import CleanupApprovalRequired, retention_inventory
from maintenance_safety import validate_model_maintenance
from runtime_paths import ModelRuntimePaths, resolve_runtime_path
from task_manager import ModelTaskManager
from services.icing_prediction import IcingPredictionService

RUN = 'run_' + 'a' * 32


def snapshot(root):
    return {str(p.relative_to(root)): (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
            for p in root.rglob('*') if p.is_file() and not p.is_symlink()}


@pytest.fixture
def history(tmp_path):
    service = tmp_path / 'backend_model'
    service.mkdir()
    paths = ModelRuntimePaths.from_environment({'MODEL_TASK_DATA_DIR': 'data/model_runs', 'ICING_OUTPUT_DIR': 'outputs/runs'},
                                                service_cwd=service, service_dir=service)
    task = paths.task_root / RUN
    results = paths.output_root / RUN
    (task / 'inputs').mkdir(parents=True)
    results.mkdir(parents=True)
    record = {'run_id': RUN, 'model_id': 'icing_prediction', 'status': 'succeeded',
              'finished_at': (datetime.now(timezone.utc) - timedelta(days=40)).isoformat(),
              'submitted_at': '2026-01-01T00:00:00+00:00',
              'input_dir': str(task / 'inputs'), 'result_dir': str(results)}
    (task / 'task.json').write_text(json.dumps(record))
    (task / 'inputs/original.nc').write_bytes(b'original-input-do-not-delete')
    (results / 'meta.json').write_text(json.dumps({'model_id': 'icing_prediction'}))
    (results / 'icing_forecast.nc').write_bytes(b'original-numerical-output')
    (results / 'frame.webp').write_bytes(b'original-image')
    return service, paths, task, results, record


@pytest.mark.parametrize('configured', ['data/model_runs', './data/model_runs'])
def test_relative_paths_use_explicit_service_cwd_even_when_probe_runs_elsewhere(history, tmp_path, monkeypatch, configured):
    service, paths, *_ = history
    elsewhere = tmp_path / 'probe-cwd'
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    resolved = resolve_runtime_path(configured, default=service / 'default', service_cwd=service)
    assert resolved == paths.task_root
    absolute = resolve_runtime_path(str(resolved), default=service / 'default', service_cwd=service)
    assert absolute == resolved
    plan = retention_inventory(paths)
    assert plan['tasks_seen'] == 1 and len(plan['candidates']) == 1
    assert plan['total_files'] == 5


@pytest.mark.parametrize('value', ['', '   '])
def test_empty_config_does_not_silently_mean_workspace_root(history, value):
    service, *_ = history
    with pytest.raises(ValueError):
        resolve_runtime_path(value, default=service, service_cwd=service)


def test_missing_roots_are_unknown_not_zero_history(tmp_path):
    paths = ModelRuntimePaths(tmp_path, tmp_path / 'missing-tasks', tmp_path / 'missing-results')
    plan = retention_inventory(paths)
    assert plan['status'] == 'blocked' and plan['blocked']


def test_manifest_is_exact_and_read_only(history):
    service, paths, task, results, _ = history
    before = snapshot(service)
    plan = retention_inventory(paths)
    assert snapshot(service) == before
    assert plan['status'] == 'requires_user_review'
    assert plan['confirmation_required'] is True and plan['execution_enabled'] is False
    assert {t['path'] for t in plan['candidates'][0]['targets']} == {str(task), str(results)}
    assert plan['total_bytes'] == sum(p.stat().st_size for p in service.rglob('*') if p.is_file())
    assert all(f['sha256'] and f['inode'] and f['device'] for t in plan['candidates'][0]['targets'] for f in t['files'])


@pytest.mark.parametrize('status', ['queued', 'running', 'cancelling', 'unknown'])
def test_active_or_unknown_tasks_prevent_a_clear_gate(history, status):
    service, paths, task, _, record = history
    record['status'] = status
    (task / 'task.json').write_text(json.dumps(record))
    before = snapshot(service)
    plan = retention_inventory(paths)
    assert plan['status'] == 'blocked'
    assert plan['candidates'] == [] and snapshot(service) == before


@pytest.mark.parametrize('change', ['missing-finish', 'corrupt-json', 'wrong-id', 'wrong-result', 'wrong-model'])
def test_incomplete_or_mismatched_evidence_is_never_a_cleanup_candidate(history, change):
    service, paths, task, results, record = history
    if change == 'missing-finish': record.pop('finished_at')
    if change == 'wrong-id': record['run_id'] = 'run_' + 'b' * 32
    if change == 'wrong-result': record['result_dir'] = str(service / 'shared-assets')
    if change == 'wrong-model': (results / 'meta.json').write_text('{"model_id":"other-model"}')
    (task / 'task.json').write_text('invalid' if change == 'corrupt-json' else json.dumps(record))
    before = snapshot(service)
    plan = retention_inventory(paths)
    assert plan['status'] == 'blocked' and plan['candidates'] == []
    assert snapshot(service) == before


def test_orphan_output_is_retained_and_reported(history):
    service, paths, *_ = history
    orphan = paths.output_root / ('run_' + 'b' * 32)
    orphan.mkdir()
    (orphan / 'meta.json').write_text('{"model_id":"icing_prediction"}')
    before = snapshot(service)
    plan = retention_inventory(paths)
    assert plan['status'] == 'blocked'
    assert any(item['path'] == str(orphan) for item in plan['blocked'])
    assert snapshot(service) == before


def test_symlink_to_shared_data_is_not_followed(history, tmp_path):
    service, paths, task, _, _ = history
    shared = tmp_path / 'real-shared-input'
    shared.mkdir()
    (shared / 'keep.nc').write_bytes(b'keep')
    (task / 'linked-data').symlink_to(shared, target_is_directory=True)
    plan = retention_inventory(paths)
    assert plan['status'] == 'blocked' and not plan['candidates']
    assert (shared / 'keep.nc').read_bytes() == b'keep'


def test_input_threshold_never_discards_record_or_result(history):
    service, paths, task, _, record = history
    record['finished_at'] = (datetime.now(timezone.utc) - timedelta(days=15)).isoformat()
    (task / 'task.json').write_text(json.dumps(record))
    plan = retention_inventory(paths)
    assert [t['kind'] for t in plan['candidates'][0]['targets']] == ['task_inputs_only']
    assert plan['total_files'] == 1


def test_history_with_external_input_binding_is_retained(history):
    service, paths, task, _, record = history
    record['input_dir'] = str(service / 'shared-inputs')
    (task / 'task.json').write_text(json.dumps(record))
    before = snapshot(service)
    plan = retention_inventory(paths)
    assert plan['status'] == 'blocked' and plan['candidates'] == []
    assert snapshot(service) == before


def test_another_task_reference_prevents_cleanup_proposal(history):
    service, paths, task, results, record = history
    other = paths.task_root / ('run_' + 'b' * 32)
    other.mkdir()
    record = {**record, 'run_id': other.name, 'result_dir': str(results),
              'input_dir': str(other / 'inputs'), 'finished_at': datetime.now(timezone.utc).isoformat()}
    (other / 'task.json').write_text(json.dumps(record))
    before = snapshot(service)
    plan = retention_inventory(paths)
    assert plan['status'] == 'blocked' and plan['candidates'] == []
    assert any('Another task' in item['reason'] for item in plan['blocked'])
    assert snapshot(service) == before


def test_hardlinked_shared_files_require_separate_review(history, tmp_path):
    service, paths, task, *_ = history
    external = tmp_path / 'external-original.nc'
    external.write_bytes(b'external-original')
    os.link(external, task / 'inputs/shared.nc')
    before = snapshot(service)
    plan = retention_inventory(paths)
    assert plan['status'] == 'blocked' and plan['candidates'] == []
    assert external.read_bytes() == b'external-original' and snapshot(service) == before


def test_legacy_cleanup_calls_fail_without_disk_or_memory_changes(history):
    service, paths, *_ = history
    manager = ModelTaskManager({}, paths.task_root)
    manager._load_existing_tasks()
    before, records = snapshot(service), json.dumps(manager._tasks, sort_keys=True)
    with pytest.raises(CleanupApprovalRequired):
        manager.cleanup_model_artifacts('icing_prediction', input_retention_days=14, record_retention_days=30)
    with pytest.raises(CleanupApprovalRequired):
        IcingPredictionService.cleanup_expired_results(object.__new__(IcingPredictionService))
    assert snapshot(service) == before and json.dumps(manager._tasks, sort_keys=True) == records


def test_startup_preserves_expired_history(history, monkeypatch):
    service, paths, *_ = history
    api = importlib.import_module('main')
    manager = ModelTaskManager({}, paths.task_root)
    manager.cleanup_model_artifacts = Mock(side_effect=AssertionError('startup attempted cleanup'))
    icing = SimpleNamespace(gfs_schedule_enabled=False, cleanup_expired_results=Mock(side_effect=AssertionError('result deletion')))
    monkeypatch.setattr(api, 'task_manager', manager)
    monkeypatch.setattr(api, 'icing_service', icing)
    before = snapshot(service)
    async def cycle():
        async with api.lifespan(api.app):
            assert manager.get(RUN)['status'] == 'succeeded'
    asyncio.run(cycle())
    assert snapshot(service) == before
    manager.cleanup_model_artifacts.assert_not_called()
    icing.cleanup_expired_results.assert_not_called()


def test_scheduled_forecast_does_not_clean_old_records(history, monkeypatch):
    service, paths, *_ = history
    api = importlib.import_module('main')
    cleanup = Mock(side_effect=AssertionError('automatic cleanup'))
    monkeypatch.setattr(api, 'task_manager', SimpleNamespace(cleanup_model_artifacts=cleanup))
    monkeypatch.setattr(api, 'icing_service', SimpleNamespace(cleanup_expired_results=cleanup))
    monkeypatch.setattr(api, 'seconds_until_next_gfs_scheduled_run', lambda: 1)
    calls = []
    async def submit(**kwargs): calls.append(kwargs)
    sleeps = []
    async def sleep(delay):
        sleeps.append(delay)
        if len(sleeps) > 1: raise asyncio.CancelledError
    monkeypatch.setattr(api, 'submit_gfs_icing_task', submit)
    monkeypatch.setattr(api.asyncio, 'sleep', sleep)
    before = snapshot(service)
    with pytest.raises(asyncio.CancelledError): asyncio.run(api.gfs_scheduler_loop())
    assert calls == [{'trigger': 'scheduled'}]
    cleanup.assert_not_called()
    assert snapshot(service) == before


def test_failed_upload_retains_received_bytes(history, monkeypatch):
    service, paths, *_ = history
    api = importlib.import_module('main')
    monkeypatch.setattr(api, 'TASK_DATA_DIR', paths.task_root)
    run_id = 'run_' + 'c' * 32
    files = [UploadFile(io.BytesIO(b'original-received-bytes'), filename='input.nc'),
             UploadFile(io.BytesIO(b'bad'), filename='bad.exe')]
    with pytest.raises(HTTPException):
        asyncio.run(api.save_uploaded_files(run_id, files, 2, ('.nc',)))
    assert (paths.task_root / run_id / 'inputs/input.nc').read_bytes() == b'original-received-bytes'


@pytest.mark.parametrize('change', ['wrong-cwd', 'wrong-fingerprint', 'old-service', 'active', 'unknown-activity'])
def test_live_maintenance_gate_rejects_disagreement(history, change):
    service, paths, *_ = history
    identity = {'service': 'model', 'cwd': str(service)}
    health = {'retention_cleanup':'user-confirmed-only', 'runtime_path_fingerprint':paths.fingerprint(),
              'activity_schema':'model-local-activity-1', 'active_task_count':0, 'queue_size':0}
    if change == 'wrong-cwd': identity['cwd'] = str(service.parent)
    if change == 'wrong-fingerprint': health['runtime_path_fingerprint'] = 'wrong'
    if change == 'old-service': health.pop('retention_cleanup')
    if change == 'active': health['queue_size'] = 1
    if change == 'unknown-activity': health['active_task_count'] = False
    with pytest.raises(RuntimeError): validate_model_maintenance(identity, paths, health, retention_inventory(paths))


def test_live_gate_counts_history_at_real_service_paths(history):
    service, paths, *_ = history
    inventory = retention_inventory(paths)
    validate_model_maintenance({'service':'model','cwd':str(service)}, paths,
        {'retention_cleanup':'user-confirmed-only','runtime_path_fingerprint':paths.fingerprint(),
         'activity_schema':'model-local-activity-1','active_task_count':0,'queue_size':0}, inventory)
    assert inventory['tasks_seen'] == 1 and len(inventory['candidates']) == 1


def test_health_proof_matches_actual_runtime_roots(history, monkeypatch):
    service, paths, *_ = history
    api = importlib.import_module('main')
    monkeypatch.setattr(api, 'SERVICE_CWD', service)
    monkeypatch.setattr(api, 'TASK_DATA_DIR', paths.task_root)
    monkeypatch.setattr(api.icing_service, 'settings', replace(api.icing_service.settings, output_root=paths.output_root))
    assert api.health()['data']['runtime_path_fingerprint'] == paths.fingerprint()
    assert api.health()['data']['retention_cleanup'] == 'user-confirmed-only'


@pytest.mark.parametrize('changed', [False, True])
def test_operator_probe_uses_managed_cwd_and_rechecks_identity(history, monkeypatch, capsys, changed):
    service, paths, *_ = history
    script = Path(__file__).resolve().parents[1] / 'scripts/model_maintenance_probe.py'
    spec = importlib.util.spec_from_file_location('isolated_maintenance_probe', script)
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    monkeypatch.setattr(probe, 'SERVICE_DIR', service)
    monkeypatch.setenv('MODEL_TASK_DATA_DIR', 'data/model_runs')
    monkeypatch.setenv('ICING_OUTPUT_DIR', 'outputs/runs')
    health = {'retention_cleanup':'user-confirmed-only', 'runtime_path_fingerprint':paths.fingerprint(),
              'activity_schema':'model-local-activity-1', 'active_task_count':0, 'queue_size':0}
    monkeypatch.setattr(probe.urllib.request, 'build_opener', lambda *a: SimpleNamespace(
        open=lambda *a, **kw: io.BytesIO(json.dumps({'code':0, 'data':health}).encode())))
    calls = []
    original = {'pid':123, 'uid':os.getuid(), 'started':'fixture-only', 'cwd':str(service)}
    def verified(*args):
        calls.append(args)
        return {**original, 'pid':124 if changed and len(calls) > 1 else 123}
    ready = Mock()
    lifecycle = SimpleNamespace(verified=verified, ready=ready,
        same_process=lambda a,b: all(a.get(k) == b.get(k) for k in original))
    monkeypatch.setitem(sys.modules, 'service_lifecycle', lifecycle)
    if changed:
        with pytest.raises(RuntimeError, match='identity changed'): probe.main()
        assert capsys.readouterr().out == ''
    else:
        probe.main()
        report = json.loads(capsys.readouterr().out)
        assert report['passed'] is True and report['inventory']['tasks_seen'] == 1
        assert len(report['inventory']['candidates']) == 1
        assert len(calls) == 2 and ready.call_count == 2


def test_cli_can_only_write_a_new_manifest(history):
    service, paths, *_ = history
    script = Path(__file__).resolve().parents[1] / 'scripts/model_cleanup_plan.py'
    env = dict(os.environ)
    env['MODEL_TASK_DATA_DIR'] = 'data/model_runs'
    env['ICING_OUTPUT_DIR'] = 'outputs/runs'
    output = service.parent / 'review.json'
    before = snapshot(service)
    args = [sys.executable, '-B', str(script), '--service-cwd', str(service), '--service-dir', str(service), '--output', str(output)]
    result = subprocess.run(args, env=env, capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert json.loads(output.read_text())['execution_enabled'] is False
    existing = output.read_bytes()
    assert subprocess.run(args, env=env, capture_output=True, timeout=20).returncode != 0
    assert output.read_bytes() == existing
    assert subprocess.run(args + ['--execute'], env=env, capture_output=True, timeout=20).returncode != 0
    assert snapshot(service) == before
