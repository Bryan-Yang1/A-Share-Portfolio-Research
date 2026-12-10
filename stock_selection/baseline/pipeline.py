"""Explicit notebook orchestration and reproducible run folders; no import-time research."""
from __future__ import annotations

from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
import hashlib
import json
import platform
import shutil
import time
import traceback
import uuid
import threading
import gc

import pandas as pd

from .config import validate_config
from .cache import atomic_json, initialize_cache
from .runtime import configure_runtime, heartbeat_record


def _json(path, value):
    atomic_json(path, value)


def _read_status(run_dir):
    return json.loads((Path(run_dir) / 'run_status.json').read_text(encoding='utf-8'))


def initialize_run(config):
    """Validate configuration and create a unique output folder and source snapshot.

    This function reads package metadata, not prices, fundamentals or fitted models.
    Call it once after editing the notebook configuration; restart at this cell
    after changing parameters to keep artifacts from different runs separate.
    """
    cfg = validate_config(config)
    resources = configure_runtime(cfg)
    root = Path(cfg['paths']['workspace']).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f'Workspace not found: {root}')
    versions = {}
    required = ['numpy', 'pandas', 'polars', 'pyarrow', 'scikit-learn', 'openpyxl', 'matplotlib']
    for name in required:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError as exc:
            raise RuntimeError(f'Missing {name}; install change_in_point_rf_rf_v1/requirements-v1.txt in this notebook kernel.') from exc
    from packaging.version import Version
    if Version(versions['scikit-learn']) < Version('1.4'):
        raise RuntimeError('scikit-learn >=1.4 is required for genuine tree-specific OOB sample indices.')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    run_dir = root / cfg['paths']['output'] / f'run_{stamp}_{uuid.uuid4().hex[:6]}'
    run_dir.mkdir(parents=True, exist_ok=False)
    cache = initialize_cache(cfg)
    _json(run_dir / 'config.json', cfg)
    _json(run_dir / 'environment.json', {'python': platform.python_version(), 'platform': platform.platform(),
                                        'packages': versions, 'created_at_utc': stamp,
                                        'resource_limits': resources})
    _json(run_dir / 'cache_reference.json', cache)
    source = Path(__file__).parent
    snapshot = run_dir / 'code_snapshot' / 'change_in_point_rf_rf_v1'
    snapshot.mkdir(parents=True)
    hashes = []
    for path in sorted(source.rglob('*')):
        if not path.is_file() or '__pycache__' in path.parts or path.suffix not in {'.py', '.csv', '.md', '.txt'}:
            continue
        relative = path.relative_to(source)
        target = snapshot / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        hashes.append({'path': str(relative), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    notebook = root / 'change-in-point_RF-RF_v1.ipynb'
    if notebook.is_file():
        shutil.copy2(notebook, run_dir / notebook.name)
    _json(run_dir / 'source_hashes.json', hashes)
    _json(run_dir / 'run_status.json', {'status': 'initialized', 'created_at_utc': stamp, 'stages': []})
    print(f'Run folder: {run_dir}\nMode: exploratory adjusted-return units; source financial vintages unverified.', flush=True)
    print(f"Checkpoints: {cache['root']}\nWorkers: {resources}; all features and history retained.", flush=True)
    return cfg, run_dir


def run_stage(run_dir, name, operation):
    """Record timing/failures around an explicitly requested notebook stage."""
    root = Path(run_dir)
    status = _read_status(root)
    record = {'name': name, 'status': 'running', 'started_at_utc': datetime.now(timezone.utc).isoformat()}
    status['status'] = 'running'
    status['stages'].append(record)
    _json(root / 'run_status.json', status)
    started = time.perf_counter()
    stop_heartbeat = threading.Event()
    lock = threading.Lock()
    config = json.loads((root / 'config.json').read_text(encoding='utf-8'))
    interval = config.get('runtime', {}).get('heartbeat_seconds', 30)

    def heartbeat():
        while not stop_heartbeat.wait(interval):
            try:
                with lock:
                    record['elapsed_seconds'] = time.perf_counter() - started
                    _json(root / 'run_status.json', status)
                    _json(root / f'progress_{name}.json', heartbeat_record(name, started))
            except OSError:
                # A heartbeat must not conceal a stage's own exception.
                pass

    worker = threading.Thread(target=heartbeat, name=f'progress-{name}', daemon=True)
    worker.start()
    print(f'[{name}] started', flush=True)
    try:
        result = operation()
    except BaseException as exc:
        stop_heartbeat.set()
        worker.join(timeout=2)
        state = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'
        with lock:
            record.update(status=state, elapsed_seconds=time.perf_counter() - started, error=f'{type(exc).__name__}: {exc}')
            status['status'] = state
            (root / f'failure_{name}.txt').write_text(traceback.format_exc(), encoding='utf-8')
            _json(root / 'run_status.json', status)
            _json(root / f'progress_{name}.json', {**heartbeat_record(name, started), 'status': state})
        print(f'[{name}] {state}; partial diagnostics remain in {root}', flush=True)
        raise
    finally:
        stop_heartbeat.set()
        worker.join(timeout=2)
    with lock:
        record.update(status='complete', elapsed_seconds=time.perf_counter() - started)
        _json(root / 'run_status.json', status)
        _json(root / f'progress_{name}.json', {**heartbeat_record(name, started), 'status': 'complete'})
    print(f'[{name}] complete ({record["elapsed_seconds"] / 60:.1f} minutes)', flush=True)
    return result


def save_portfolio_results(result, run_dir, cfg):
    """Persist the accounting ledgers before analysis, including on later chart failures."""
    folder = Path(run_dir) / 'portfolios'
    folder.mkdir(parents=True, exist_ok=True)
    # Holdings are already partitioned by portfolio/year by run_portfolios().
    csv_names = {'daily', 'monthly', 'decisions', 'schedule', 'execution_drag', 'shadow_daily'}
    for name, frame in result.items():
        if hasattr(frame, 'manifest') and hasattr(frame, 'scan'):
            _json(folder / f'{name}_ledger_manifest.json', frame.manifest())
            continue
        if not isinstance(frame, pd.DataFrame) or name == 'holdings':
            continue
        if name in csv_names:
            frame.to_csv(folder / f'{name}.csv', index=False)
        elif len(frame.columns):
            frame.to_parquet(folder / f'{name}.parquet', index=False)
    _json(folder / 'accounting_metadata.json', result.get('metadata', {}))
    trades = result['trades']
    if cfg['run'].get('fail_if_no_integrated_trades', True):
        if hasattr(trades, 'scan'):
            import polars as pl
            has_integrated_trades = (not trades.empty and
                trades.scan().filter(pl.col('portfolio') == 'C11').select(pl.len()).collect(engine='streaming').item() > 0)
        else:
            has_integrated_trades = not trades.empty and 'portfolio' in trades and trades.portfolio.eq('C11').any()
        if not has_integrated_trades:
            raise RuntimeError('C11 executed no trades. Ledgers were saved; inspect refits, industry coverage and order rejection reasons before interpreting performance.')
    return folder


def complete_run(run_dir):
    """Mark completion only after accounting, analysis and export stages succeed."""
    root = Path(run_dir)
    status = _read_status(root)
    latest = {r['name']: r for r in status['stages']}
    required = ['data', 'features', 'preprocessing', 'labels', 'models', 'targets',
                'portfolios', 'exports', 'analysis']
    failed = [name for name in required if latest.get(name, {}).get('status') != 'complete']
    if failed:
        raise RuntimeError(f'Cannot mark a run complete; unresolved stages: {failed}')
    inventory = [{'path': str(p.relative_to(root)), 'bytes': p.stat().st_size}
                 for p in sorted(root.rglob('*')) if p.is_file()]
    pd.DataFrame(inventory).to_csv(root / 'artifact_inventory.csv', index=False)
    status.update(status='complete', completed_at_utc=datetime.now(timezone.utc).isoformat())
    _json(root / 'run_status.json', status)
    print(f'Completed. Open {root / "analysis" / "results_readout.md"}', flush=True)
    return root


def run_full(config):
    """Optional script API. Nothing happens until this is explicitly called."""
    configure_runtime(config)  # Set the Polars pool before importing any readers.
    from .data import load_data
    from .features import build_feature_panel
    from .models import prepare_feature_panel, build_labels, fit_predict_rolling
    from .portfolio import build_targets, run_portfolios
    from .diagnostics import analyze_results

    cfg, run_dir = initialize_run(config)
    data = run_stage(run_dir, 'data', lambda: load_data(cfg['paths']['workspace'], cfg, run_dir))
    features = run_stage(run_dir, 'features', lambda: build_feature_panel(data, cfg, run_dir))
    # Complete disclosures remain in audited files; later stages consume only
    # monthly feature partitions and the disk-backed market arrays.
    data.pop('financials', None)
    gc.collect()
    prepared = run_stage(run_dir, 'preprocessing', lambda: prepare_feature_panel(features['panel'], cfg, run_dir))
    labels, cohorts = run_stage(run_dir, 'labels', lambda: build_labels(data, prepared, cfg, run_dir))
    models = run_stage(run_dir, 'models', lambda: fit_predict_rolling(data, prepared, labels, cohorts, cfg, run_dir))
    targets = run_stage(run_dir, 'targets', lambda: build_targets(data, features, models, cfg, run_dir))
    portfolios = run_stage(run_dir, 'portfolios', lambda: run_portfolios(data, targets, cfg, run_dir))
    run_stage(run_dir, 'exports', lambda: save_portfolio_results(portfolios, run_dir, cfg))
    analysis = run_stage(run_dir, 'analysis', lambda: analyze_results(data, features, models, portfolios, labels, cohorts, cfg, run_dir))
    complete_run(run_dir)
    return {'run_dir': run_dir, 'config': cfg, 'analysis': analysis}
