from __future__ import annotations

from pathlib import Path

import yaml

from experiments.gec_ccp.scripts.prepare_gec_ccp_ffno_joint_vs_independent import (
    DEFAULT_SOURCE,
    TARGETS,
    independent_config,
)


def test_independent_configs_only_keep_selected_target_contract() -> None:
    source = yaml.safe_load(DEFAULT_SOURCE.read_text(encoding="utf-8"))

    for target in TARGETS:
        cfg = independent_config(source, target=target, run_root=Path("runs/example"))
        train = cfg["models"]["ffno"]
        assert [item["id"] for item in cfg["dataset"]["targets"]] == [target]
        assert list(cfg["preprocessing"]["scalers"]["target_transforms"]) == [target]
        assert cfg["eval"]["target_vars_for_score"] == [target]
        assert train["target_vars"] == [target]
        assert train["selection"]["weights"] == {target: 1.0}
        assert cfg["inference"]["ood"]["physics"] == {"enabled": False}
        assert cfg["inference"]["ood"]["qoi"]["uniformity"]["target"] == target
        assert train["model_cfg"] == source["models"]["ffno"]["model_cfg"]
        assert train["optimizer"] == source["models"]["ffno"]["optimizer"]
        assert cfg["preprocessing"]["split"] == source["preprocessing"]["split"]
        assert cfg["seed"] == source["seed"]


def test_epoch_override_is_for_smoke_validation_only() -> None:
    source = yaml.safe_load(DEFAULT_SOURCE.read_text(encoding="utf-8"))
    cfg = independent_config(
        source,
        target="ne",
        run_root=Path("runs/smoke"),
        epochs=2,
    )
    train = cfg["models"]["ffno"]
    assert train["epochs"] == 2
    assert train["selection"]["early_stopping"]["patience_epochs"] == 2
