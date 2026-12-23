"""GEC-CCP electron-density profile assimilation experiment helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

import yaml

from plasma_surrogate.core.dataset_io import load_dataset
from plasma_surrogate.data.geometry_context import GeometryContext
from plasma_surrogate.infer import InferenceResult, Predictor
from plasma_surrogate.infer.optimize import OptimizeResult, optimize
from plasma_surrogate.infer.profiles import extract_radial_profile


def load_cases(run_root: Path) -> dict[str, dict[str, Any]]:
    cfg = yaml.safe_load((run_root / "resolved_config.yaml").read_text(encoding="utf-8"))
    return {str(case["case_id"]): case for case in load_dataset(cfg, run_root).cases}


def load_interpolation_predictor(run_root: Path, model_id: str) -> Predictor:
    engine = Predictor.load(
        run_root,
        checkpoint_dir=f"models/{model_id}/eval_protocol/interp/checkpoints",
        inference={"qoi": {"enabled": False}},
    )
    if str(engine.model.device) != "cpu":
        raise RuntimeError(f"CPU-only experiment requested, model device={engine.model.device}")
    grid = engine.result_metadata["grid"]
    if grid["coord_units"] != {"r": "m", "z": "m"} or grid["coord_source"] not in {"coord_grid", "rz_linear"}:
        raise ValueError("GEC-CCP requires physical r,z coordinates in metres")
    return engine


def case_inputs(case: dict[str, Any]) -> tuple[dict[str, str], dict[str, Any]]:
    geom = {"geom_id": str(case.get("geom_id", "default")), "structure_npz": str(case["structure_npz"])}
    return geom, {"mode": "steady", "value": float(case["axis"])}


def sample_profile(
    engine: Predictor, field: np.ndarray, context: GeometryContext, z_m: float, r_m: np.ndarray,
) -> np.ndarray:
    sampled = extract_radial_profile(
        field, context, z_m=z_m, r_m=r_m, coord_units=engine.result_metadata["grid"]["coord_units"]
    )
    if not np.all(sampled.valid) or not np.all(np.isfinite(sampled.values)):
        raise ValueError(f"invalid electron-density profile at r_m={sampled.r_m[~sampled.valid].tolist()}")
    return sampled.values


@dataclass(frozen=True)
class LinearNeProfileObservation:
    """Electron-density observations and a fixed linear-error covariance."""

    r_m: np.ndarray
    z_m: float
    ne_obs: np.ndarray
    density_scale: float
    covariance_scaled: np.ndarray
    case_id: str = ""

    def __post_init__(self) -> None:
        r = np.asarray(self.r_m, dtype=np.float64).reshape(-1)
        ne = np.asarray(self.ne_obs, dtype=np.float64).reshape(-1)
        cov = np.asarray(self.covariance_scaled, dtype=np.float64)
        if r.size == 0 or r.shape != ne.shape:
            raise ValueError("observation r_m and ne_obs must be non-empty vectors of equal length")
        if cov.shape != (r.size, r.size):
            raise ValueError(f"observation covariance must have shape={(r.size, r.size)}; got={cov.shape}")
        if not np.all(np.isfinite(r)) or not np.all(np.isfinite(ne)):
            raise ValueError("observation locations and electron densities must be finite")
        if not np.isfinite(float(self.density_scale)) or float(self.density_scale) <= 0.0:
            raise ValueError("observation density_scale must be finite and > 0")
        if not np.all(np.isfinite(cov)) or not np.allclose(cov, cov.T, rtol=0.0, atol=1.0e-12):
            raise ValueError("observation covariance must be finite and symmetric")
        try:
            np.linalg.cholesky(cov)
        except np.linalg.LinAlgError as exc:
            raise ValueError("observation covariance must be positive definite") from exc


def build_linear_profile_covariance(
    ne_obs: np.ndarray,
    *,
    point_rel_sigma: float,
    calibration_rel_sigma: float,
    floor_rel_sigma: float,
    surrogate_sigma_scaled: np.ndarray | None = None,
    jitter: float = 1.0e-10,
) -> tuple[float, np.ndarray]:
    """Build a fixed covariance without transforming electron density to log space."""

    ne = np.asarray(ne_obs, dtype=np.float64).reshape(-1)
    if ne.size == 0 or not np.all(np.isfinite(ne)):
        raise ValueError("ne_obs must be a non-empty finite vector")
    scale = float(np.sqrt(np.mean(ne * ne)))
    if scale <= 0.0:
        raise ValueError("ne_obs RMS must be > 0")
    point = float(point_rel_sigma)
    calibration = float(calibration_rel_sigma)
    floor = float(floor_rel_sigma)
    if min(point, calibration, floor) < 0.0:
        raise ValueError("profile uncertainty scales must be >= 0")
    if surrogate_sigma_scaled is None:
        surrogate = np.zeros_like(ne)
    else:
        surrogate = np.asarray(surrogate_sigma_scaled, dtype=np.float64).reshape(-1)
        if surrogate.shape != ne.shape or np.any(surrogate < 0.0) or not np.all(np.isfinite(surrogate)):
            raise ValueError("surrogate_sigma_scaled must be finite, non-negative, and match ne_obs")
    ne_scaled = ne / scale
    diagonal = (point * np.abs(ne_scaled)) ** 2 + floor**2 + surrogate**2
    common = calibration * ne_scaled
    cov = np.diag(diagonal) + np.outer(common, common)
    cov += np.eye(ne.size, dtype=np.float64) * float(jitter)
    return scale, cov


class LinearNeProfileAssimilation:
    """Attach a fixed, physical-unit electron-density objective to an engine."""

    def __init__(
        self,
        predictor: Predictor,
        *,
        observation: LinearNeProfileObservation,
        fixed_cond: dict[str, float],
        setpoints: dict[str, float],
        nuisance_rel_sigma: dict[str, float],
    ) -> None:
        self.predictor = predictor
        self.observation = observation
        self.fixed_cond = {str(k): float(v) for k, v in fixed_cond.items()}
        self.setpoints = {str(k): float(v) for k, v in setpoints.items()}
        self.nuisance_rel_sigma = {str(k): float(v) for k, v in nuisance_rel_sigma.items()}
        if set(self.setpoints) != set(self.nuisance_rel_sigma):
            raise ValueError("setpoints and nuisance_rel_sigma must have the same keys")
        for key, value in self.setpoints.items():
            if not np.isfinite(value) or value == 0.0:
                raise ValueError(f"setpoint {key!r} must be finite and non-zero")
            sigma = self.nuisance_rel_sigma[key]
            if not np.isfinite(sigma) or sigma <= 0.0:
                raise ValueError(f"nuisance relative sigma for {key!r} must be finite and > 0")
        self._chol = np.linalg.cholesky(np.asarray(observation.covariance_scaled, dtype=np.float64))

    def predict(
        self,
        cond: dict[str, float],
        *,
        geom: dict[str, Any],
        axis: dict[str, Any],
        save_outputs: bool = False,
    ) -> InferenceResult:
        overlap = sorted(set(cond) & set(self.fixed_cond))
        if overlap:
            raise ValueError(f"searched conditions overlap fixed assimilation conditions: {overlap}")
        merged = {**self.fixed_cond, **{str(k): float(v) for k, v in cond.items()}}
        result = self.predictor.predict(merged, geom=geom, axis=axis, save_outputs=save_outputs)
        pred = sample_profile(
            self.predictor, result.fields_phys["ne"], self.predictor.geometry(geom, axis=axis),
            self.observation.z_m, self.observation.r_m,
        )
        obs = np.asarray(self.observation.ne_obs, dtype=np.float64)
        residual_scaled = (pred - obs) / float(self.observation.density_scale)
        whitened = np.linalg.solve(self._chol, residual_scaled)
        chi2 = float(np.dot(whitened, whitened))
        prior_parts: dict[str, float] = {}
        for key, setpoint in self.setpoints.items():
            relative_offset = (float(merged[key]) / float(setpoint)) - 1.0
            prior_parts[key] = float((relative_offset / self.nuisance_rel_sigma[key]) ** 2)
        prior_total = float(sum(prior_parts.values()))
        rel_l2 = float(np.linalg.norm(pred - obs) / max(np.linalg.norm(obs), 1.0e-30))
        rmse = float(np.sqrt(np.mean((pred - obs) ** 2)))

        result.qoi.update(
            {
                "assimilation_objective_linear": chi2 + prior_total,
                "profile_linear_chi2": chi2,
                "profile_linear_reduced_chi2": chi2 / float(obs.size),
                "profile_linear_rel_l2": rel_l2,
                "profile_linear_rmse": rmse,
                "nuisance_prior_total": prior_total,
            }
        )
        for key, value in prior_parts.items():
            result.qoi[f"nuisance_prior_{key}"] = float(value)
        result.diagnostics["assimilation_profile_sample_count"] = float(obs.size)
        return result

    def optimize(
        self, method: str, *, space: dict[str, tuple[float, float]], initial: dict[str, float],
        geom: dict[str, Any], axis: dict[str, Any], n_trials: int, seed: int,
        metric: str = "profile_linear_rel_l2", tpe_startup_trials: int = 15,
    ) -> OptimizeResult:
        """Compare the same fixed measurements, reactor and starting point across samplers."""
        cfg: dict[str, Any] = {"initial_cond": initial}
        if method == "tpe":
            cfg.update(sampler="tpe", n_startup_trials=tpe_startup_trials, multivariate=True)
        elif method == "cmaes":
            cfg.update(sampler="cmaes", n_startup_trials=1, sigma0=0.25, popsize=9, x0=initial)
        elif method != "random":
            raise ValueError(f"unsupported method={method!r}")
        result = optimize(
            self.predict, space=space, geom_space={}, geom_ref=geom, axis=axis,
            n_trials=n_trials, seed=seed, backend="random" if method == "random" else "optuna",
            backend_cfg=cfg, output_cfg={"save_fields": "none"},
            objective_cfg={"mode": "weighted_sum", "terms": [{"key": metric, "direction": "min", "weight": 1.0}]},
        )
        if result.status != "succeeded" or result.invalid_trial_count:
            failed = next((trial.get("error") for trial in result.trials if "error" in trial), result.status)
            raise RuntimeError(f"{method} failed with {result.invalid_trial_count} invalid trials: {failed}")
        return result
