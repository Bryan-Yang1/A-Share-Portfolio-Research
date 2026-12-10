"""Explicit V2 stages, qualified checkpoints, source snapshots and exports."""
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
import hashlib
import json
import platform
import shutil
import uuid

import pandas as pd

from .config import validate_config
from .core.cache import atomic_json, initialize_cache, file_digest
from .core.runtime import configure_runtime
from .core.pipeline import run_stage

REQUIRED_STAGES = ('data', 'alpha', 'targets', 'reference', 'risk', 'portfolios', 'exports', 'analysis')


def initialize_run(config):
    cfg = validate_config(config)
    cfg.pop('_cache', None)
    resources = configure_runtime(cfg)
    root = Path(cfg['paths']['workspace'])
    package = Path(__file__).parent
    implementation = [{'path': str(path.relative_to(package)), 'sha256': file_digest(path)}
                      for path in sorted(package.rglob('*.py')) if '__pycache__' not in path.parts]
    cfg['implementation_identity'] = hashlib.sha256(json.dumps(implementation, sort_keys=True).encode()).hexdigest()
    from .alpha import qualify_reuse
    cfg['alpha_source_identity'] = qualify_reuse(cfg)
    versions = {name: metadata.version(name) for name in
                ['numpy', 'pandas', 'polars', 'pyarrow', 'scipy', 'scikit-learn', 'openpyxl', 'matplotlib', 'psutil']}
    # Include risk-estimation dependencies (especially SciPy) in cache identity.
    cfg['v2_package_versions'] = versions
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    run_dir = root / cfg['paths']['output'] / f'run_{stamp}_{uuid.uuid4().hex[:6]}'
    run_dir.mkdir(parents=True, exist_ok=False)
    cache = initialize_cache(cfg)
    atomic_json(run_dir / 'config.json', cfg)
    atomic_json(run_dir / 'environment.json', {'created_at_utc': stamp, 'python': platform.python_version(),
        'platform': platform.platform(), 'packages': versions, 'resources': resources})
    atomic_json(run_dir / 'cache_reference.json', cache)
    atomic_json(run_dir / 'source_hashes.json', implementation)
    snapshot = run_dir / 'code_snapshot' / package.name
    for path in sorted(package.rglob('*')):
        if not path.is_file() or '__pycache__' in path.parts or path.suffix not in {'.py', '.json', '.md', '.csv', '.txt'}:
            continue
        target = snapshot / path.relative_to(package)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    notebook = root / 'RF-RF_v2.ipynb'
    if notebook.is_file():
        shutil.copy2(notebook, run_dir / notebook.name)
    atomic_json(run_dir / 'run_status.json', {'status': 'initialized', 'created_at_utc': stamp, 'stages': []})
    print(f'V2 outputs: {run_dir}\nAlpha mode: {cfg["alpha"]["mode"]}; four candidates share one RF stream.\nCheckpoints: {cache["root"]}', flush=True)
    return cfg, run_dir


def save_portfolio_results(result, cfg, run_dir):
    folder = Path(run_dir) / 'portfolios'
    folder.mkdir(parents=True, exist_ok=True)
    for name, value in result.items():
        if hasattr(value, 'manifest'):
            atomic_json(folder / f'{name}_manifest.json', value.manifest())
        elif isinstance(value, pd.DataFrame):
            if name in {'daily', 'monthly', 'decisions', 'schedule'}:
                value.to_csv(folder / f'{name}.csv', index=False)
            elif len(value.columns):
                value.to_parquet(folder / f'{name}.parquet', index=False)
    atomic_json(folder / 'metadata.json', result.get('metadata', {}))
    trades = result['trades']
    if cfg['run'].get('fail_if_no_integrated_trades', True):
        import polars as pl
        for candidate in cfg['risk']['candidates']:
            count = (0 if trades.empty else trades.scan().filter(pl.col('portfolio') == candidate)
                     .select(pl.len()).collect(engine='streaming').item())
            if not count:
                raise RuntimeError(f'{candidate} executed no trades; inspect forecasts, model availability and execution events')
    return folder


def complete_run(run_dir):
    root = Path(run_dir)
    status = json.loads((root / 'run_status.json').read_text())
    latest = {row['name']: row for row in status['stages']}
    missing = [name for name in REQUIRED_STAGES if latest.get(name, {}).get('status') != 'complete']
    if missing:
        raise RuntimeError(f'Cannot complete V2 with unresolved stages: {missing}')
    status.update(status='complete', completed_at_utc=datetime.now(timezone.utc).isoformat())
    atomic_json(root / 'run_status.json', status)
    inventory = [{'path': str(path.relative_to(root)), 'bytes': path.stat().st_size}
                 for path in sorted(root.rglob('*')) if path.is_file()]
    pd.DataFrame(inventory).to_csv(root / 'artifact_inventory.csv', index=False)
    print(f'V2 complete: {root / "analysis" / "results_readout.md"}', flush=True)
    return root


def run_full(config):
    """Optional script entry point. No work starts until explicitly called."""
    configure_runtime(config)
    from .alpha import load_market_data, build_or_load_alpha
    from .reference import build_alpha_targets, build_reference_book
    from .risk import generate_risk_forecasts
    from .execution import run_portfolios
    from .diagnostics import analyze_results
    cfg, run_dir = initialize_run(config)
    data = run_stage(run_dir, 'data', lambda: load_market_data(cfg, run_dir))
    alpha = run_stage(run_dir, 'alpha', lambda: build_or_load_alpha(data, cfg, run_dir))
    targets = run_stage(run_dir, 'targets', lambda: build_alpha_targets(data, alpha, cfg, run_dir))
    reference = run_stage(run_dir, 'reference', lambda: build_reference_book(data, targets, cfg, run_dir))
    risk = run_stage(run_dir, 'risk', lambda: generate_risk_forecasts(data, reference, cfg, run_dir))
    portfolios = run_stage(run_dir, 'portfolios', lambda: run_portfolios(data, reference, risk, cfg, run_dir))
    run_stage(run_dir, 'exports', lambda: save_portfolio_results(portfolios, cfg, run_dir))
    analysis = run_stage(run_dir, 'analysis', lambda: analyze_results(data, reference, risk, portfolios, cfg, run_dir))
    complete_run(run_dir)
    return {'run_dir': run_dir, 'analysis': analysis}
