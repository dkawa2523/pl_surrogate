"""The 19 research recipes must be comparable and usable by the public fit command."""
from pathlib import Path
import subprocess
import sys

import pytest

from plasma_surrogate.core.config import read_config
from plasma_surrogate.pipeline.runtime_context import model_names
from scripts import generate_benchmarkrun_ext0520_configs as gec


def test_matrix_has_complete_distinct_inputs_and_a_common_objective(tmp_path: Path):
    data = tmp_path / "my dataset"
    subprocess.run([sys.executable, gec.__file__, "--run-root", tmp_path, "--dataset-root", data,
                    "--seeds", "412", "--sizes", "27"], check=True, cwd=tmp_path)
    paths = sorted((tmp_path / "configs/seed_412/n27").glob("*.yaml"))
    assert len(paths) == 19
    reference = read_config(paths[0])
    for path in paths:
        cfg = read_config(path)
        model = path.stem
        assert model_names(cfg) == [model]
        assert cfg["seed"] == 412 and Path(cfg["run_dir"]) == tmp_path / "seed_412/n27" / model
        dataset = cfg["dataset"]
        assert dataset == reference["dataset"]
        assert Path(dataset["root"]) == data and dataset["index_csv"] == "index_27.csv"
        assert dataset["cond_columns"] == ["PP0", "Td", "gamma", "PA"]
        assert dataset["validation"]["reject_same_input_different_output"]
        assert [t["id"] for t in dataset["targets"]] == ["ne", "ni", "Te", "phi"]
        split = cfg["preprocessing"]["split"]
        assert split["seed"] == 7 and split["interp_mode"] == "marginal"
        assert cfg["eval_protocol"]["mode"] == "dual_axis"
        assert cfg["eval_protocol"]["interp_weight"] == cfg["eval_protocol"]["extrap_weight"] == 0.5
        assert cfg["eval"]["primary_metric"] == "surrogate_quality_score"
        assert cfg["train"]["loss"] == reference["train"]["loss"]
        assert cfg["train"]["loss"]["protocol"] == "plasma_surrogate_v3"
        assert cfg["train"]["loss"]["supervised"]["mask"] == "plasma_only"
        features = cfg["preprocessing"]["coord_features"]
        assert features["scaling"]["fit_scope"] == "train_split" and features["require_case_variation"]
        table_only = model.startswith("global_")
        assert features["usage"] == ("supervision_only" if table_only else "model_input")
        assert (cfg["runtime"]["input_mode"] == "table_only") == table_only
        settings = cfg["models"][model]
        kind = settings.get("kind", model)
        selection = settings["selection"]
        assert selection["mode"] == "best_val_spatial_objective"
        assert selection["weights"] == dict.fromkeys(["ne", "ni", "Te", "phi"], 0.25)
        assert selection["case_aggregation"] == {"median_weight": 1.0, "p90_weight": 0.25, "worst_weight": 0.1}
        assert selection["spatial"]["gradient_weight"] == 0.1
        assert selection["spatial"]["boundary_weight"] == 0.25
        if model == "unetpp_attn":
            assert kind == "unetpp" and settings["model_cfg"]["conv_cfg"]["attention_cfg"]["enabled"]
        if model == "geom_deeponet_pod":
            assert kind == "deeponet_pod" and cfg["runtime"]["structure"]["descriptor_profile"] == "struct_desc_v2"
        if model == "deeponet_plasma":
            assert settings["model_cfg"]["sensor_pool_mode"] == "set_mlp_pool"


def test_repeat_is_independent_of_base_recipe_and_preserves_selection_semantics(tmp_path):
    for model in ("global_mlp", "deeponet_pod", "fno"):
        tuned = gec.spatial_v3(model, 78, 413, tmp_path)
        base = gec.build_config(model, 78, 411, tmp_path)
        assert tuned["train"]["loss"] == base["train"]["loss"]
        section = tuned["models"][model]
        for key in ("weights", "spatial", "case_aggregation", "mode"):
            assert section["selection"][key] == base["models"][model]["selection"][key]
        assert section["selection"]["warmup_epochs"] == 8
        assert section["selection"]["eval_every_n_epochs"] == 2
        assert section["epochs"] == (160 if model == "deeponet_pod" else 200)
        assert section["lr"] == (0.0006 if model == "global_mlp" else 0.0003)
        if model != "global_mlp":
            assert section["selection"]["early_stopping"]["patience_epochs"] == 32
        if model == "deeponet_pod":
            assert section["model_cfg"]["basis"]["rank"] == 24
        if model == "fno":
            assert section["model_cfg"]["spectral_cfg"]["width"] == 96
            assert base["models"][model]["model_cfg"]["spectral_cfg"]["width"] == 64
    with pytest.raises(ValueError, match="n78"):
        gec.spatial_v3("fno", 27, 413, tmp_path)
