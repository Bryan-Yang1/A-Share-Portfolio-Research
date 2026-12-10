"""Atomic, source/configuration/code-qualified checkpoints for full research runs.

Only local source metadata is inspected when forming an identity. Source values
are not loaded here. Cache reuse is never based on an output's age alone.
"""
from __future__ import annotations

from importlib import metadata
from pathlib import Path
import hashlib
import json
import os
import platform
import uuid

import pandas as pd


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.part-' + uuid.uuid4().hex)
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _configuration(cfg):
    value = {k: v for k, v in cfg.items() if not k.startswith('_')}
    value = json.loads(json.dumps(value, default=str))
    for control in ['resume_checkpoints', 'force_rebuild']:
        value.get('runtime', {}).pop(control, None)
    return value


def _configuration_digest(cfg):
    # Controls are excluded from the stable cache identity, but may not be
    # toggled inside an initialized run: doing so could disable completion
    # checks while writing into an already qualified array directory.
    value = {k: v for k, v in cfg.items() if not k.startswith('_')}
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def initialize_cache(cfg):
    """Qualify reuse by configuration, implementation, environment and source stats."""
    root = Path(cfg['paths']['workspace']).resolve()
    sources, seen = [], set()
    for key, value in sorted(cfg['paths'].items()):
        if key in {'workspace', 'output', 'cache'}:
            continue
        path = (root / str(value)).resolve()
        if not path.exists():
            sources.append({'input': key, 'path': str(path), 'exists': False})
            continue
        candidates = [path] if path.is_file() else sorted(
            p for p in path.rglob('*') if p.is_file() and p.suffix in {'.parquet', '.xlsx', '.csv', '.json'})
        for candidate in candidates:
            if candidate in seen:
                continue
            seen.add(candidate)
            stat = candidate.stat()
            sources.append({'input': key, 'path': str(candidate), 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns})
    package = Path(__file__).parent
    implementation = [{'path': str(p.relative_to(package)), 'sha256': file_digest(p)}
                      for p in sorted(package.rglob('*')) if p.is_file() and '__pycache__' not in p.parts
                      and (p.suffix == '.py' or (p.parent.name == 'assets' and p.suffix == '.csv'))]
    versions = {'python': platform.python_version(), 'platform': platform.platform(), 'machine': platform.machine()}
    for name in ['numpy', 'pandas', 'polars', 'pyarrow', 'scikit-learn', 'joblib', 'numexpr', 'threadpoolctl']:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = 'not_installed'
    configuration = _configuration(cfg)
    payload = {'format_version': 2, 'configuration': configuration, 'sources': sources,
               'implementation': implementation, 'versions': versions}
    identity = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()
    if cfg.get('runtime', {}).get('force_rebuild', False) or not cfg.get('runtime', {}).get('resume_checkpoints', True):
        identity += '-fresh-' + uuid.uuid4().hex[:10]
    directory = root / cfg['paths'].get('cache', 'change-in-point_RF-RF_v1_cache') / identity
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / 'identity.json'
    if not manifest.exists():
        atomic_json(manifest, {'identity': identity, **payload,
                    'source_identity_method': 'resolved path + size + mtime_ns; force rebuild if source metadata was preserved during replacement'})
    cfg['_cache'] = {'identity': identity, 'root': str(directory), 'config_sha256': _configuration_digest(cfg)}
    return cfg['_cache']


class CacheContext:
    def __init__(self, cfg, stage):
        context = cfg.get('_cache') or initialize_cache(cfg)
        if context.get('config_sha256') != _configuration_digest(cfg):
            raise RuntimeError('Configuration changed after run initialization. Initialize a fresh run and rerun from data loading; do not mix stage configurations.')
        self.identity = context['identity']
        self.directory = Path(context['root']) / stage
        self.directory.mkdir(parents=True, exist_ok=True)
        self.enabled = bool(cfg.get('runtime', {}).get('resume_checkpoints', True))

    def path(self, name, suffix=''):
        result = (self.directory / (str(name) + suffix)).resolve()
        if not result.is_relative_to(self.directory.resolve()):
            raise ValueError('Checkpoint paths must remain inside their stage directory')
        result.parent.mkdir(parents=True, exist_ok=True)
        return result

    def _marker(self, name):
        return self.path(name, '.complete.json')

    def completed(self, key):
        if not self.enabled or not self._marker(key).is_file():
            return False
        try:
            record = json.loads(self._marker(key).read_text(encoding='utf-8'))
            return record.get('identity') == self.identity and record.get('status') == 'complete'
        except (OSError, ValueError):
            return False

    def mark_complete(self, key, metadata=None):
        atomic_json(self._marker(key), {'identity': self.identity, 'status': 'complete',
                                       'metadata': metadata or {}})

    def save_json(self, key, value):
        path = self.path(key, '.json')
        atomic_json(path, value)
        self.mark_complete(key, {'format': 'json', 'bytes': path.stat().st_size, 'sha256': file_digest(path)})
        return path

    def load_json(self, key):
        if not self.completed(key):
            return None
        path = self.path(key, '.json')
        if not path.is_file():
            return None
        marker = json.loads(self._marker(key).read_text(encoding='utf-8')).get('metadata', {})
        if marker.get('sha256') != file_digest(path):
            raise RuntimeError(f'Checkpoint checksum mismatch: {path}; set runtime.force_rebuild=True.')
        return json.loads(path.read_text(encoding='utf-8'))

    def save_frame(self, key, frame):
        path = self.path(key, '.parquet')
        temporary = path.with_name(path.name + '.part-' + uuid.uuid4().hex)
        try:
            frame.to_parquet(temporary, index=False)
            os.replace(temporary, path)
        finally:
            if temporary.exists():
                temporary.unlink()
        self.mark_complete(key, {'format': 'parquet', 'rows': len(frame),
                                'bytes': path.stat().st_size, 'sha256': file_digest(path)})
        return path

    def load_frame(self, key):
        if not self.completed(key):
            return None
        path = self.path(key, '.parquet')
        if not path.is_file():
            return None
        marker = json.loads(self._marker(key).read_text(encoding='utf-8')).get('metadata', {})
        if marker.get('sha256') != file_digest(path):
            raise RuntimeError(f'Checkpoint checksum mismatch: {path}; set runtime.force_rebuild=True.')
        frame = pd.read_parquet(path)
        if len(frame) != marker.get('rows'):
            raise RuntimeError(f'Checkpoint row count mismatch: {path}')
        return frame


def get_cache_context(cfg, stage='data'):
    return CacheContext(cfg, stage)
