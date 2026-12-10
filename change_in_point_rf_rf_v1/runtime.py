"""Small runtime controls; numerical thread limits do not reduce research scope."""
from __future__ import annotations

import os
import sys
import time

_THREAD_LIMITER = None


def configure_runtime(cfg):
    """Call before importing NumPy/Polars, then again after configuration edits.

    A fresh kernel is necessary to release the old notebook's arrays and set
    Polars' thread pool. Existing NumPy/BLAS pools are capped using threadpoolctl.
    """
    global _THREAD_LIMITER
    settings = cfg.get('runtime', {})
    numerical = int(settings.get('numerical_threads', 1))
    polars = int(settings.get('polars_threads', 1))
    for variable in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                     'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMEXPR_MAX_THREADS']:
        os.environ[variable] = str(numerical)
    os.environ['POLARS_MAX_THREADS'] = str(polars)
    if 'polars' in sys.modules:
        actual = sys.modules['polars'].thread_pool_size()
        if actual > polars:
            raise RuntimeError(f'Polars already has {actual} worker threads. Restart the kernel, then run from the first cell to apply the {polars}-thread limit.')
        polars = actual
    if 'numexpr' in sys.modules:
        sys.modules['numexpr'].set_num_threads(numerical)
    if 'numpy' in sys.modules:
        from threadpoolctl import threadpool_limits
        _THREAD_LIMITER = threadpool_limits(limits=numerical)
    requested = cfg.get('models', {}).get('n_jobs', 1)
    requested = 1 if requested is None else int(requested)
    if requested == 0:
        raise ValueError('models.n_jobs cannot be zero')
    if requested < 0:
        requested = max(1, (os.cpu_count() or 1) + 1 + requested)
    cap = int(settings.get('rf_max_workers', 1))
    effective = min(requested, cap)
    cfg['models']['n_jobs'] = effective
    return {'numerical_threads': numerical, 'polars_threads': polars, 'rf_workers': effective}


def resident_memory_bytes():
    """Current resident memory, best effort. Avoid ru_maxrss, which is a peak."""
    try:
        import psutil
        return int(psutil.Process().memory_info().rss)
    except (ImportError, OSError):
        return None


def heartbeat_record(stage, started):
    from datetime import datetime, timezone
    return {'stage': stage, 'heartbeat_at_utc': datetime.now(timezone.utc).isoformat(),
            'elapsed_seconds': time.perf_counter() - started,
            'resident_memory_bytes': resident_memory_bytes(),
            'meaning': 'The stage is alive; completed batches/refits are reported separately.'}
