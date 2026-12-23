"""Run a controlled ablation of affine scaling and low-density clipping.

The electron and ion densities remain in linear physical space.  Only their
affine scaler, scaler-fit mask, or an explicitly declared lower physical bound
is changed.  Te uses the previously selected log1p+zscore preprocessing and phi
uses identity+zscore in every run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_gec_ccp_target_preprocessing_ablation import ablation_args, run_ablation


SCHEMES: dict[str, dict[str, Any]] = {
    "zscore_plasma": {"scaler": "zscore", "fit_scope": "plasma_only", "lower": None},
    "robust_plasma": {"scaler": "robust", "fit_scope": "plasma_only", "lower": None},
    "minmax_plasma": {"scaler": "minmax", "fit_scope": "plasma_only", "lower": None},
    "zscore_all": {"scaler": "zscore", "fit_scope": "all", "lower": None},
    "zscore_clip_1e12": {"scaler": "zscore", "fit_scope": "plasma_only", "lower": 1.0e12},
    "zscore_clip_1e13": {"scaler": "zscore", "fit_scope": "plasma_only", "lower": 1.0e13},
    "zscore_clip_1e14": {"scaler": "zscore", "fit_scope": "plasma_only", "lower": 1.0e14},
    "zscore_clip_1e15": {"scaler": "zscore", "fit_scope": "plasma_only", "lower": 1.0e15},
}


def _target_spec(*, scaler: str, fit_scope: str, lower: float | None) -> dict[str, Any]:
    clip: dict[str, Any]
    if lower is None:
        clip = {"mode": "none"}
    else:
        # The very high finite upper bound makes this a lower-only clip for the
        # present dataset while satisfying the physical_bounds contract.
        clip = {"mode": "physical_bounds", "min": float(lower), "max": 1.0e30}
    return {
        "value_transform": "identity",
        "scaler": str(scaler),
        "fit_scope": str(fit_scope),
        "clip": clip,
        "floor": 0.0,
    }


def main() -> int:
    args = ablation_args(__doc__, "gec_ccp_linear_density_scaling_ablation_v1", SCHEMES, ("ffno",))
    transforms = {}
    for scheme, spec in SCHEMES.items():
        fields = {density: _target_spec(**spec) for density in ("ne", "ni")}
        for name in ("Te", "phi"):
            fields[name] = _target_spec(scaler="zscore", fit_scope="plasma_only", lower=None)
        fields["Te"]["value_transform"] = "log1p"
        transforms[scheme] = fields

    references = {}
    if not args.force and args.epochs_cap is None:
        references["zscore_plasma"] = Path("runs/gec_ccp_target_preprocessing_ablation_v1") / f"seed_{args.seed}" / "temperature_log"
    manifest = {
        "experiment": "GEC-CCP linear-density affine scaling and lower clipping ablation v1",
        "invariants": {
            "density_value_transform": "identity",
            "Te": "log1p then train-only plasma zscore",
            "phi": "identity then train-only plasma zscore",
            "evaluation": "inverse transformed physical units against original unclipped test fields",
        },
        "schemes": SCHEMES,
        "reference_runs": {
            model: str(references["zscore_plasma"] / model) for model in args.models if references
        },
    }
    return run_ablation(args, "linear_density_scaling_v1", transforms, manifest, references)


if __name__ == "__main__":
    raise SystemExit(main())
