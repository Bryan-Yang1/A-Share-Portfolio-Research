"""Load the V5 experiment and reuse the qualified V4 market and execution settings."""
from pathlib import Path
from copy import deepcopy
import json
import math

from portfolio_execution.equity_simulator.core.archive_paths import relocate_path


def relocate_market_config(frozen, workspace):
    """Use current mounts for frozen market settings and retain their recorded root."""
    cfg = deepcopy(frozen)
    archive = cfg.setdefault("_archive_workspace", cfg["paths"]["workspace"])
    workspace = Path(workspace).resolve()
    cfg["paths"]["workspace"] = str(workspace)
    for key, value in cfg["paths"].items():
        if key != "workspace" and Path(value).is_absolute():
            cfg["paths"][key] = str(relocate_path(value, workspace, archive))
    return cfg


def load_config(workspace, config_path="configs/stock_model.json"):
    workspace = Path(workspace).resolve()
    overrides = json.loads((workspace / config_path).read_text(encoding="utf-8"))
    reference_run = (workspace / overrides["v4_reference_run"]).resolve()
    feature_run = (workspace / overrides["feature_run"]).resolve()
    market_cfg = relocate_market_config(
        json.loads((reference_run / "config_frozen.json").read_text(encoding="utf-8")),
        workspace,
    )
    keep = ("paths", "run", "data", "runtime", "evidence", "industry", "stock_universe",
            "accounting", "features", "preprocessing", "models", "portfolio", "execution", "costs", "risk")
    cfg = {section: market_cfg[section].copy() for section in keep}
    cfg["paths"].update(output="outputs/v5", cache="RF_RF_v5_cache", benchmark_index_data="index_daily")
    for section in ("run", "models", "preprocessing"):
        cfg[section].update(overrides[section])
    cfg["features"].update(enabled_feature_ids=None)
    cfg["portfolio"].update(save_daily_holdings=True, detail_portfolios=["RF_BASE"])
    cfg["v5"] = overrides["v5"].copy()
    settings = cfg["v5"]
    settings.update(feature_run=str(feature_run), v4_reference_run=str(reference_run))
    holdings = settings["target_holdings"]
    industry_cap = settings["industry_weight_cap"]
    if not isinstance(holdings, int) or holdings < 1 or not 1 / holdings <= industry_cap <= 1:
        raise ValueError("The portfolio needs a positive target count and a feasible industry cap.")
    if cfg["portfolio"]["execution_lag_sessions"] != 1:
        raise ValueError("The reused market configuration must use next-session execution.")
    if settings["liquidity_min_adv_cny"] is None:
        settings["liquidity_min_adv_cny"] = (cfg["portfolio"]["initial_capital_cny"] /
            (holdings * cfg["portfolio"]["liquidity_participation_cap"]))
    floor = settings["liquidity_min_adv_cny"]
    if not math.isfinite(floor) or floor < 0:
        raise ValueError("The formation ADV threshold must be finite and nonnegative.")
    n_months = cfg["models"]["training_months"]
    if not isinstance(n_months, int) or n_months < 1:
        raise ValueError("Training history must be a positive integer number of consecutive months.")
    for key in ("exploratory_cohort_coverage", "minimum_training_factor_coverage", "feature_retention"):
        if not 0 < cfg["models"][key] <= 1:
            raise ValueError(f"models.{key} must be in (0, 1].")
    if not 0 < cfg["models"]["label_tail_fraction"] < 0.5:
        raise ValueError("Extreme-class tail fractions must be in (0, 0.5).")
    cfg["drawdown"] = {"benchmark": settings["market_benchmark"],
                       "sensitivity_benchmark_code": settings["sensitivity_benchmark"],
                       "benchmark_path": cfg["paths"]["benchmark_index_data"]}
    return cfg, market_cfg
