"""Resolve the portable release workspace and its private archived inputs."""

import json
from pathlib import Path

from data_preparation.archive_sources import SOURCE_DIRECTORIES, source_location


MARKER = Path(".local-workspace.json")
STOCK_RUN = "run_20261115T185230Z_ef1b97"
FEATURE_RUN = "run_20261115T155655Z_f1da5d"
MARKET_RUN = "run_20261122T092556734727Z"
ALLOCATION_RUN = "run_20261122T164447298521Z"
RESIDUAL_RUN = "run_20261123T062047230213Z"
V4_RUN = "run_20261115T064539Z_17d9b3"
V1_RUN = "run_20261025T115155Z_f59b07"
V1_MARKET_CACHE = "305c67bcc0ca89ce841040980d3d9b89fda771b9e118723d919d0678cfcd9f52"


def staging(root):
    path = Path(root) / MARKER
    if not path.is_file():
        raise FileNotFoundError("Run notebook 01 and stage the original data workspace first.")
    return json.loads(path.read_text(encoding="utf-8"))


def mode(root):
    return staging(root)["mode"]


def archived_path(root, value):
    """Map an absolute path recorded by an earlier run to this release tree."""
    path = Path(value)
    root = Path(root)
    if not path.is_absolute():
        return source_location(path)
    if path.is_relative_to(root):
        return root / source_location(path.relative_to(root))
    anchors = {
        "outputs", "configs",
        "feature_construction_output", "RF_RF_v5_cache",
        "change-in-point_RF-RF_v1_output", "change-in-point_RF-RF_v1_cache",
    } | SOURCE_DIRECTORIES.keys()
    for index, part in enumerate(path.parts):
        if part in anchors:
            return root / source_location(Path(*path.parts[index:]))
    return path


def archived_paths(root, value):
    if isinstance(value, dict):
        return {key: archived_paths(root, item) for key, item in value.items()}
    if isinstance(value, list):
        return [archived_paths(root, item) for item in value]
    if isinstance(value, str) and value.startswith("/"):
        return str(archived_path(root, value))
    return value


def read_archived_json(root, path):
    return archived_paths(root, json.loads(Path(path).read_text(encoding="utf-8")))


def stock_configuration(root, run_dir):
    """Use the saved effective stock parameters with a local market configuration."""
    from stock_selection.config import load_config

    local, market = load_config(root)
    stock = read_archived_json(root, Path(run_dir) / "config.json")
    stock["paths"]["workspace"] = str(root)
    for key in ("feature_run", "v4_reference_run"):
        stock["v5"][key] = local["v5"][key]
    return stock, market
