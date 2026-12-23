"""Predict physical fields and diagnostics using the fitted inputs from a run."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np

from plasma_surrogate.core.artifact_store import ArtifactStore
from plasma_surrogate.core.cond_utils import build_cond_vector_with_axis
from plasma_surrogate.core.contracts import (
    validate_geom_deeponet_siren_descriptor_contract,
    validate_pod_descriptor_contract,
)
from plasma_surrogate.core.input_modes import (
    DEEPONET_POD_DESCRIPTOR_DIM_EFFECTIVE_KEY,
    DESCRIPTOR_PROFILE_KEY,
    GEOM_DEEPONET_SIREN_DESCRIPTOR_DIM_EFFECTIVE_KEY,
    GEOMETRY_PROVIDER_MODE_EFFECTIVE_KEY,
    INPUT_MODE_EFFECTIVE_KEY,
    INPUT_MODES,
    STRUCTURE_ADAPTER_MODE_EFFECTIVE_KEY,
    TABLE_ONLY,
    TABLE_PLUS_STRUCTURE,
)
from plasma_surrogate.core.model_input_policy import validate_model_input_mode
from plasma_surrogate.core.model_specs import get_model_spec
from plasma_surrogate.core.target_roles import inference_symbols, optional_physics_target, resolve_physics_symbol_keys
from plasma_surrogate.data.geometry_context import GeometryContext, build_signed_distance_fields
from plasma_surrogate.data.geometry_provider import GeometryProviderLike, PROVIDER_MODE_PARAMETRIC_PARTS, normalize_geom_ref
from plasma_surrogate.features.geometry_feature_store import hash_array, hash_json
from plasma_surrogate.features.structure_feature_registry import PART_SDF_CHANNELS, VACUUM_CHANNELS
from plasma_surrogate.features.structure_descriptors import build_case_structure_descriptor, build_structure_descriptor
from plasma_surrogate.infer.batch import aggregate_inference_results
from plasma_surrogate.infer.contracts import (
    normalize_effective_meta_dict,
    validate_output_head_metadata_contract,
)
from plasma_surrogate.infer.derived_fields import (
    compute_configured_derived_fields,
)
from plasma_surrogate.infer.diagnostics import collect_inference_diagnostics
from plasma_surrogate.infer.features import InferenceFeatureBuilder
from plasma_surrogate.infer.optimize import optimize, trial_geometry
from plasma_surrogate.infer.cases import InferenceCase
from plasma_surrogate.infer.output_writer import (
    case_summary_row, diagnostics_maps_enabled, write_batch_summary, write_optimization_outputs,
    write_case_index, write_single_run_outputs,
)
from plasma_surrogate.infer.predictor import predict_fields
from plasma_surrogate.infer.qoi import _config_string_list, compute_inference_qoi
from plasma_surrogate.models.heads.plasma_head import PlasmaHead
from plasma_surrogate.preprocessing.case_structure import load_case_structure_npz
from plasma_surrogate.preprocessing.scalers import TransformBundle
from plasma_surrogate.preprocessing.spatial_features import part_sdf_maps_from_stack
from plasma_surrogate.preprocessing.schema import AxisSchema, CondSchema


def _config_bool(raw: Any, *, default: bool = False) -> bool:
    if raw is None:
        return bool(default)
    if isinstance(raw, bool):
        return raw
    text = str(raw).strip().lower()
    if text in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise ValueError(f"invalid boolean config value: {raw!r}")


def _normalize_derived_fields_config(raw: Any) -> list[dict[str, Any]] | None:
    if raw is None:
        return None
    if not isinstance(raw, list):
        raise ValueError("inference.derived_fields must be a list of field configs")
    out: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("each inference.derived_fields item must be a mapping")
        out.append(dict(item))
    return out


@dataclass
class InferenceResult:
    fields_model: dict[str, np.ndarray]
    fields_phys: dict[str, np.ndarray]
    derived: dict[str, np.ndarray]
    qoi: dict[str, float]
    diagnostics: dict[str, Any]
    case_key: str = ""
    geometry: dict[str, np.ndarray] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)


class Predictor:
    @staticmethod
    def load(
        run_dir: str | Path, *, checkpoint_dir: str | Path | None = None,
        inference: dict[str, Any] | None = None, output_dir: str | Path | None = None,
        geometry_provider: GeometryProviderLike | str | Path | None = None,
    ) -> Predictor:
        """Restore a saved model. Relative checkpoint paths start at the preprocessing run."""
        from plasma_surrogate.infer.loading import load_predictor

        request = {"run_dir": run_dir, "inference": {} if inference is None else inference}
        if checkpoint_dir is not None:
            request["checkpoint_dir"] = checkpoint_dir
        return load_predictor(request, geometry_provider=geometry_provider, output_dir=output_dir)

    @staticmethod
    def _postprocess_positive_fields(
        fields: dict[str, np.ndarray],
        *,
        positive_vars: list[str] | None,
        floor: float,
    ) -> dict[str, np.ndarray]:
        names = {str(v) for v in (positive_vars or [])}
        if not names:
            return fields
        out: dict[str, np.ndarray] = {}
        floor_value = float(floor)
        if not np.isfinite(floor_value):
            raise ValueError("postprocess.positive_floor must be finite")
        for key, value in fields.items():
            arr = np.asarray(value, dtype=np.float32)
            if key in names:
                arr = np.where(np.isfinite(arr), np.maximum(arr, floor_value), arr).astype(np.float32)
            out[key] = arr
        return out

    def _resolve_boundary_operator_inputs(self, fields_phys: dict[str, np.ndarray]) -> dict[str, np.ndarray] | None:
        if not any((self.ood_cfg.get(key) or {}).get("enabled") for key in ("physics", "boundary_operator")):
            return None
        keys = resolve_physics_symbol_keys(
            list(fields_phys), symbols=inference_symbols(self.ood_cfg),
            target_role_schema=self.target_role_schema, context="inference physics",
        )
        return {symbol: fields_phys[key] for symbol, key in keys.items()}

    def __init__(
        self,
        model: Any,
        cond_schema: CondSchema,
        axis_schema: AxisSchema,
        geometry_provider: GeometryProviderLike,
        output_dir: str | Path,
        transform_bundle: TransformBundle | None = None,
        cond_stats: dict[str, Any] | None = None,
        phi_mode: str = "direct",
        phi_hybrid_steps: int = 3,
        poisson_refine_iters: int = 0,
        ood_cfg: dict[str, Any] | None = None,
        feature_store: Any = None,
        deeponet_head: Any | None = None,
        coord_feature_scaler: dict[str, Any] | None = None,
        coord_feature_pack: dict[str, Any] | None = None,
        coord_distance_transform_stats: dict[str, Any] | None = None,
        grid_input_features_cfg: dict[str, Any] | None = None,
        input_mode: str = TABLE_PLUS_STRUCTURE,
        input_mode_meta: dict[str, Any] | None = None,
        checkpoint_meta: dict[str, Any] | None = None,
        target_role_schema: dict[str, Any] | None = None,
        static_spatial_feature_pack: dict[str, Any] | None = None,
        case_structure_feature_pack_meta: dict[str, Any] | None = None,
        structure_descriptor_pack_meta: dict[str, Any] | None = None,
    ):
        self.model = model
        self.spec = get_model_spec(model.model_type)
        self.checkpoint_meta = checkpoint_meta or {}
        self.result_metadata = {}
        self.cond_schema = cond_schema
        self.axis_schema = axis_schema
        self.geometry_provider = geometry_provider
        self.store = ArtifactStore(output_dir)
        self.transforms = transform_bundle
        self.cond_stats = cond_stats or {}
        self.phi_mode = str(phi_mode)
        self.plasma_head = PlasmaHead(mode=self.phi_mode, jacobi_iters=int(phi_hybrid_steps))
        self.poisson_refine_iters = int(poisson_refine_iters)
        self.ood_cfg = ood_cfg or {}
        self.derived_fields_cfg = _normalize_derived_fields_config(
            self.ood_cfg.get("derived_fields")
        )
        self.derived_fields_strict = _config_bool(self.ood_cfg.get("derived_fields_strict"), default=False)
        self.feature_store = feature_store
        self.deeponet_head = deeponet_head
        self.feature_builder = InferenceFeatureBuilder(
            geometry_provider=self.geometry_provider,
            coord_feature_scaler=coord_feature_scaler,
            coord_feature_pack=coord_feature_pack,
            coord_distance_transform_stats=coord_distance_transform_stats,
            grid_input_features_cfg=grid_input_features_cfg,
            static_spatial_feature_pack=static_spatial_feature_pack,
            case_structure_feature_pack_meta=case_structure_feature_pack_meta,
        )
        spatial_meta = case_structure_feature_pack_meta or {}
        self._case_input_fields = tuple(spatial_meta.get("case_input_fields", {}))
        self.input_mode = str(input_mode or TABLE_PLUS_STRUCTURE).strip().lower()
        if self.input_mode not in set(INPUT_MODES):
            raise ValueError(f"inference input_mode must be one of {list(INPUT_MODES)}; got={self.input_mode!r}")
        self.input_mode_meta = normalize_effective_meta_dict(input_mode_meta)
        self.input_mode_meta.setdefault(INPUT_MODE_EFFECTIVE_KEY, self.input_mode)
        if self.input_mode_meta[INPUT_MODE_EFFECTIVE_KEY] != self.input_mode:
            raise ValueError(
                f"inference input_mode: key={INPUT_MODE_EFFECTIVE_KEY!r}, "
                f"expected={self.input_mode!r}, got={self.input_mode_meta[INPUT_MODE_EFFECTIVE_KEY]!r}"
            )
        self.provider_mode_effective = str(getattr(geometry_provider, "provider_mode", "fixed")).strip().lower() or "fixed"
        requested_provider = self.input_mode_meta.get(GEOMETRY_PROVIDER_MODE_EFFECTIVE_KEY, self.provider_mode_effective)
        if self.provider_mode_effective != requested_provider:
            raise ValueError(
                f"inference provider mode: key={GEOMETRY_PROVIDER_MODE_EFFECTIVE_KEY!r}, "
                f"expected={requested_provider!r}, got={self.provider_mode_effective!r}"
            )
        if self.input_mode == TABLE_ONLY:
            validate_model_input_mode(self.spec.name, self.input_mode)
        self.target_role_schema = dict(target_role_schema or {})
        validate_output_head_metadata_contract(
            model=model, checkpoint_meta=checkpoint_meta, target_role_schema=self.target_role_schema,
        )
        descriptor_meta = structure_descriptor_pack_meta or {}
        case_specific_descriptor = bool(descriptor_meta.get("case_specific"))
        self.structure_descriptor_profile_effective = self.input_mode_meta.get(DESCRIPTOR_PROFILE_KEY, "none")
        self._descriptor_dim = self._resolve_descriptor_dim(checkpoint_meta, case_specific_descriptor)
        self._descriptor_cache: dict[str, np.ndarray] = {}
        self._case_descriptor_feature_names = descriptor_meta.get("feature_names")
        self._case_descriptor_coord_grid_hash = descriptor_meta.get("coord_grid_hash")
        self._case_structure_descriptor_dim = self._descriptor_dim if case_specific_descriptor else 0
        self._case_varying_domain = bool(spatial_meta.get("case_varying_domain"))
        if self._case_varying_domain and (self.phi_mode != "direct" or self.poisson_refine_iters):
            raise ValueError("case_varying_domain requires phi_mode=direct and no poisson_refine without per-case boundary data")
        self._uses_case_spatial_features = False
        self.spatial_channels = (
            self.feature_builder.resolve_coord_feature_channels(model, case_input_fields=self._case_input_fields)
            if self.spec.requires_spatial_features else []
        )
        if case_structure_feature_pack_meta and self.spatial_channels:
            if self._case_input_fields and self.spatial_channels != spatial_meta.get("logical_channels"):
                raise ValueError("checkpoint feature channels must match the fitted channel order for case_input_fields")
            self._uses_case_spatial_features = not set(self.spatial_channels).isdisjoint(
                case_structure_feature_pack_meta["case_channels"]
            )
        elif self._case_input_fields:
            raise ValueError("checkpoint requires a grid model for fitted case_input_fields")

    @property
    def requires_case_structure(self) -> bool:
        return self._case_varying_domain or self._uses_case_spatial_features or self._case_structure_descriptor_dim > 0

    @property
    def _can_generate_structure(self) -> bool:
        return (
            self.provider_mode_effective == PROVIDER_MODE_PARAMETRIC_PARTS
            and self._uses_case_spatial_features
            and not (self._case_varying_domain or self._case_input_fields or self._case_structure_descriptor_dim)
            and set(self.spatial_channels).isdisjoint(VACUUM_CHANNELS)
        )

    def _resolve_descriptor_dim(self, checkpoint_meta: dict[str, Any] | None, case_specific: bool) -> int:
        family = self.spec.family
        if family == "pod_deeponet":
            validate = validate_pod_descriptor_contract
            dim_key = DEEPONET_POD_DESCRIPTOR_DIM_EFFECTIVE_KEY
        elif family == "geom_deeponet_siren":
            validate = validate_geom_deeponet_siren_descriptor_contract
            dim_key = GEOM_DEEPONET_SIREN_DESCRIPTOR_DIM_EFFECTIVE_KEY
        else:
            return 0
        meta = validate(
            input_mode=self.input_mode,
            adapter_mode=self.input_mode_meta.get(STRUCTURE_ADAPTER_MODE_EFFECTIVE_KEY, "auto"),
            descriptor_profile=self.structure_descriptor_profile_effective,
            provider_mode=self.provider_mode_effective,
            checkpoint_meta=checkpoint_meta,
            case_specific=case_specific,
            require_checkpoint_metadata=True,
        )
        return int(meta[dim_key])

    def _descriptor_vector(self, geom_ref: dict[str, Any], geom_ctx: GeometryContext) -> np.ndarray:
        key = hash_json(geom_ref)
        if key not in self._descriptor_cache:
            descriptor = build_structure_descriptor(self.structure_descriptor_profile_effective, geom_ctx)
            vector = np.asarray(descriptor.vector, dtype=np.float32).reshape(-1)
            if vector.size != self._descriptor_dim:
                raise ValueError(
                    f"{self.spec.name} descriptor dim mismatch between checkpoint and runtime geometry: "
                    f"checkpoint={self._descriptor_dim}, runtime={vector.size}"
                )
            self._descriptor_cache[key] = vector
        return self._descriptor_cache[key]

    def _build_cond_vector(self, cond: dict[str, Any], axis: dict[str, Any]) -> np.ndarray:
        cond_vec = build_cond_vector_with_axis(cond, float(axis.get("value", 0.0)), self.cond_schema, self.axis_schema)
        if self.transforms is not None:
            return self.transforms.transform_cond(cond_vec[None, :])[0]
        return cond_vec

    def _validate_geom_ref(self, geom: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(geom, dict):
            raise TypeError("geom must be a mapping")
        supports_params = bool(getattr(self.geometry_provider, "supports_geom_param", False))
        if "geom_param" in geom:
            selector = "geom_param"
        elif geom.get("alternative_id") is not None:
            selector = "alternative_id"
        else:
            selector = None
        if "structure_npz" in geom:
            if not self.requires_case_structure:
                raise ValueError("geom.structure_npz was supplied but the checkpoint does not use case-specific structure")
            if selector is not None:
                raise ValueError(f"geom.structure_npz cannot be combined with geom.{selector}")
            path = geom["structure_npz"]
            if not isinstance(path, (str, Path)) or not str(path).strip():
                raise ValueError("geom.structure_npz must be a nonempty path")
            reference = {key: value for key, value in geom.items() if key != "structure_npz"}
            return {**normalize_geom_ref(reference), "structure_npz": str(Path(path).resolve())}
        if self.requires_case_structure and not (selector == "geom_param" and self._can_generate_structure):
            raise ValueError("geom.structure_npz is required by this checkpoint's case-specific structure input")
        if selector is not None:
            if self.input_mode == TABLE_ONLY:
                raise ValueError(f"runtime.input_mode=table_only does not allow geom_ref.{selector}")
            if not supports_params:
                raise ValueError(
                    f"geom_ref.{selector} requires provider_mode=parametric_parts; "
                    f"got provider_mode={getattr(self.geometry_provider, 'provider_mode', 'fixed')!r}"
                )
        out = normalize_geom_ref(geom)
        if selector is None and self._descriptor_dim and supports_params:
            # Force parametric_parts reconstruction so part_mask_stack is populated for descriptor lane.
            out["geom_param"] = {}
        return out

    @staticmethod
    def _case_key(cond: dict[str, Any], axis: dict[str, Any], geom: dict[str, Any]) -> str:
        payload = {
            "cond": {k: float(v) for k, v in sorted(cond.items())},
            "axis": {"mode": str(axis.get("mode", "steady")), "value": float(axis.get("value", 0.0))},
            "geom": geom,
        }
        return hash_json(payload)

    def _compute_derived_fields(self, fields_phys: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        fields = self.derived_fields_cfg
        if fields is None:
            fields = [{"operator": "electric_field_magnitude", "id": "E_mag"}]
        return compute_configured_derived_fields(
            fields_phys,
            fields,
            symbols=inference_symbols(self.ood_cfg),
            target_role_schema=self.target_role_schema,
            strict=self.derived_fields_strict,
        )

    def _get_geom_ctx(self, geom_ref: dict[str, Any], axis: dict[str, Any]) -> GeometryContext:
        if self.feature_store is not None:
            axis_value = float(axis.get("value", 0.0))
            axis_mode = str(axis.get("mode", "steady"))
            return self.feature_store.get_context(
                geom_ref=geom_ref,
                axis_value=axis_value,
                axis_mode=axis_mode,
                geometry_provider=self.geometry_provider,
            )
        return self.geometry_provider.get(geom_ref)

    def _resolve_axis_samples(self, axis_cfg: dict[str, Any]) -> list[dict[str, Any]]:
        if not isinstance(axis_cfg, dict):
            raise ValueError("inference axis must be a mapping")
        unsupported = sorted(set(axis_cfg) - {"mode", "value", "unit", "aggregation", "window", "n_points"})
        if unsupported:
            raise ValueError(f"inference axis has unsupported settings: {unsupported}")
        mode = str(axis_cfg.get("mode", self.axis_schema.mode))
        if mode != self.axis_schema.mode:
            raise ValueError(f"axis mode mismatch: expected={self.axis_schema.mode} got={mode}")
        if "unit" in axis_cfg and axis_cfg["unit"] != self.axis_schema.unit:
            raise ValueError(f"axis unit mismatch: expected={self.axis_schema.unit!r} got={axis_cfg['unit']!r}")
        unit = {"unit": axis_cfg["unit"]} if "unit" in axis_cfg else {}

        def finite_value(raw: Any, label: str) -> float:
            try:
                if not np.isscalar(raw) or isinstance(raw, (bool, np.bool_)):
                    raise ValueError
                value = float(raw)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{label} must be a finite scalar") from exc
            if not np.isfinite(value):
                raise ValueError(f"{label} must be a finite scalar")
            return value

        aggregation = str(axis_cfg.get("aggregation", "single"))
        if aggregation == "single":
            if "window" in axis_cfg or "n_points" in axis_cfg:
                raise ValueError("axis.window and axis.n_points require window_mean or window_max aggregation")
            value = finite_value(axis_cfg.get("value", 0.0), "axis.value")
            if mode == "steady" and value != 0.0:
                raise ValueError("steady axis.value must be 0")
            return [{"mode": mode, "value": value, **unit}]
        if aggregation not in {"window_mean", "window_max"}:
            raise ValueError(f"Unsupported axis aggregation: {aggregation}")
        if mode not in {"time", "phase_sincos"}:
            raise ValueError(f"axis aggregation '{aggregation}' requires time/phase_sincos mode, got={mode}")
        if "value" in axis_cfg:
            raise ValueError("axis.value is unused for window aggregation; specify axis.window")
        if "window" not in axis_cfg:
            raise ValueError(f"axis.window is required for {aggregation}")
        window = axis_cfg["window"]
        if not isinstance(window, (list, tuple)) or len(window) != 2:
            raise ValueError("axis.window must be [lo, hi]")
        lo, hi = finite_value(window[0], "axis.window[0]"), finite_value(window[1], "axis.window[1]")
        if lo > hi:
            raise ValueError("axis.window requires lo <= hi")
        raw_points = finite_value(axis_cfg.get("n_points", 5), "axis.n_points")
        n_points = int(raw_points)
        if n_points != raw_points:
            raise ValueError("axis.n_points must be an integer")
        if n_points < 1:
            raise ValueError("axis.n_points must be >= 1")
        values = np.linspace(lo, hi, n_points, dtype=np.float32)
        if mode == "phase_sincos":
            # Keep phase in [0, 1) for periodic axis encoding.
            values = np.mod(values, 1.0)
        if not np.all(np.isfinite(values)):
            raise ValueError("axis.window must produce finite model inputs")
        return [{"mode": mode, "value": float(v), **unit} for v in values.tolist()]

    def predict(
        self, cond: dict[str, Any], *, geom: dict[str, Any] | None = None,
        axis: dict[str, Any] | None = None, save_outputs: bool = False,
    ) -> InferenceResult:
        """Predict a snapshot or a window. Only an explicit save updates the output index."""
        result = self._predict(
            cond, geom={} if geom is None else geom, axis={} if axis is None else axis,
            save_outputs=save_outputs,
        )
        if save_outputs:
            write_case_index(self.store.root, [case_summary_row(role="single", case_id="single", result=result)])
        return result

    def _predict(
        self, cond: dict[str, Any], *, geom: dict[str, Any], axis: dict[str, Any], save_outputs: bool,
    ) -> InferenceResult:
        axis_samples = self._resolve_axis_samples(axis)
        aggregation = str(axis.get("aggregation", "single"))
        if aggregation == "single":
            return self._predict_sample(cond, geom, axis_samples[0], save_outputs)
        runs = [
            self._predict_sample(cond, geom, sample, save_outputs)
            for sample in axis_samples
        ]
        result = aggregate_inference_results(runs, aggregation)
        sample_keys = [run.case_key for run in runs]
        result.metadata["axis_request"] = dict(axis)
        result.diagnostics.update(axis_aggregation=aggregation, axis_sample_keys=sample_keys)
        if aggregation == "window_mean":
            result.metadata["axis"] = dict(axis)
            result.metadata["aggregation"] = {
                "mode": aggregation, "sample_keys": sample_keys,
                "fields_phys": "mean_of_physical_predictions",
                "fields_model": "mean_of_model_predictions",
                "derived": "mean_of_per_sample_derived_fields",
            }
        else:
            result.metadata["aggregation"] = {
                "mode": aggregation, "sample_keys": sample_keys,
                "selection": "maximum_sample_uniformity", "selected_sample_key": result.case_key,
            }
        result.case_key = hash_json({"axis_request": axis, "axis_sample_keys": sample_keys})
        if save_outputs:
            result.artifacts = write_single_run_outputs(self.store, result)
        return result

    def geometry(
        self, geom: dict[str, Any] | None = None, *, axis: dict[str, Any] | None = None,
    ) -> GeometryContext:
        """Resolve the same case-specific geometry used by prediction."""
        sample = self._resolve_axis_samples({} if axis is None else axis)[0]
        _, context, _ = self._geometry({} if geom is None else geom, sample)
        return context

    def _geometry(
        self, geom: dict[str, Any], axis: dict[str, Any],
    ) -> tuple[dict[str, Any], GeometryContext, dict[str, np.ndarray] | None]:
        geom_ref = self._validate_geom_ref(geom)
        if "structure_npz" in geom_ref:
            path = Path(geom_ref["structure_npz"])
            base_geom = self._get_geom_ctx({"geom_id": geom_ref["geom_id"]}, axis=axis)
            if not path.is_file():
                raise FileNotFoundError(f"geom.structure_npz not found: {path}")
            payload = path.read_bytes()
            structure = load_case_structure_npz(
                BytesIO(payload), shape=base_geom.mask_plasma.shape, path_label=path,
                case_input_fields=self._case_input_fields,
                require_mask_plasma=bool(self._case_varying_domain or self._case_structure_descriptor_dim),
            )
            geom_ref["structure_sha256"] = sha256(payload).hexdigest()
            geom_ctx = self._case_structure_geometry(
                base_geom, structure.get("mask_plasma", base_geom.mask_plasma), case_varying_domain=self._case_varying_domain
            )
            if geom_ctx is not base_geom and self.phi_mode != "direct":
                raise ValueError(
                    f"geom.structure_npz changes the plasma mask; phi_mode={self.phi_mode!r} "
                    "requires boundary data for that geometry"
                )
            return geom_ref, geom_ctx, structure
        if self._uses_case_spatial_features:
            # Generate only the changing inputs and reuse the fitted static maps.
            # Storing a full geometry cache for every trial would duplicate the fixed chamber.
            context = self.geometry_provider.get(geom_ref)
            stack = context.regions["part_mask_stack"]
            structure = {"mask_plasma": context.mask_plasma, "part_mask_stack": stack,
                         "mask_coil": context.regions["solid_union_mask"]}
            if not set(self.spatial_channels).isdisjoint(PART_SDF_CHANNELS):
                structure.update(part_sdf_maps_from_stack(stack))
            return geom_ref, context, structure
        return geom_ref, self._get_geom_ctx(geom_ref, axis), None

    @staticmethod
    def _case_structure_geometry(
        base: GeometryContext, mask_plasma: np.ndarray, *, case_varying_domain: bool
    ) -> GeometryContext:
        if case_varying_domain and not np.any(mask_plasma > 0.5):
            raise ValueError("geom.structure_npz requires a nonempty mask_plasma for case_varying_domain")
        if not case_varying_domain and np.array_equal(mask_plasma > 0.5, base.mask_plasma > 0.5):
            return base
        signed = build_signed_distance_fields(mask_plasma)
        # Case NPZ defines the domain but carries no electrode or wafer map.
        return replace(
            base,
            mask_plasma=mask_plasma,
            distance_signed=signed,
            distance_any=np.abs(signed),
            dist0=np.maximum(signed, 0),
            regions={},
            bc_dir_mask=None,
            bc_dir_value=None,
            permittivity_source="unavailable",
        )

    def _postprocess_fields(
        self,
        *,
        raw_pred: dict[str, np.ndarray],
        geom_ctx: GeometryContext,
        cond_vec: np.ndarray,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray | None, dict[str, np.ndarray]]:
        fields_model = {k: np.asarray(v, dtype=np.float32) for k, v in raw_pred.items()}
        output_keys = () if self.deeponet_head is not None else (getattr(self.model, "output_keys", ()) or ())
        if self.transforms is not None:
            output_keys = self.transforms.y_order
        learned_fields = {key: value for key, value in fields_model.items() if key != "rho_eff" or key in output_keys}
        if self.transforms is not None:
            fields_phys = self.transforms.inverse_field_dict(learned_fields)
        else:
            fields_phys = learned_fields

        head_in = {}
        for key, value in fields_phys.items():
            arr = np.asarray(value, dtype=np.float32)
            if arr.ndim == 3:
                arr = arr[None, ...]
            head_in[key] = arr
        symbols = inference_symbols(self.ood_cfg)
        if self.phi_mode == "direct":
            potential_key = optional_physics_target(
                "potential", list(fields_phys), symbols=symbols, target_role_schema=self.target_role_schema,
            )
        else:
            potential_key = resolve_physics_symbol_keys(
                list(fields_phys), symbols=symbols, target_role_schema=self.target_role_schema,
                required=("potential",), context="inference potential postprocess",
            )["potential"]
        if potential_key is None:
            head_out, head_aux = head_in, {}
        else:
            head_kwargs = {}
            if self.phi_mode == "deeponet_poisson":
                rho_eff = fields_model.get("rho_eff")
                if rho_eff is not None:
                    head_kwargs["rho_eff_model"] = rho_eff[None, ...]
                if self.transforms is not None:
                    def inverse_potential(values: np.ndarray) -> np.ndarray:
                        return self.transforms.inverse_field_dict({potential_key: values})[potential_key]

                    head_kwargs["inverse_potential"] = inverse_potential
            head_out, head_aux = self.plasma_head.apply(
                head_in,
                geom_ctx=geom_ctx,
                refine_iters=self.poisson_refine_iters,
                deeponet_head=self.deeponet_head,
                cond_vec=cond_vec,
                potential_key=potential_key,
                **head_kwargs,
            )
        fields_phys = {}
        for key in head_aux:
            head_out.setdefault(key, head_aux[key])
        for key, value in head_out.items():
            arr = np.asarray(value, dtype=np.float32)
            fields_phys[key] = arr[0] if arr.ndim == 4 and arr.shape[0] == 1 else arr

        post_cfg = self.ood_cfg.get("postprocess") or {}
        if "floor" in post_cfg:
            raise ValueError("inference.postprocess.floor was replaced by positive_floor")
        floor_raw = post_cfg.get("positive_floor")
        fields_phys = self._postprocess_positive_fields(
            fields_phys,
            positive_vars=_config_string_list(post_cfg.get("positive_vars")),
            floor=1.0e-30 if floor_raw is None else float(floor_raw),
        )
        return fields_model, fields_phys, fields_phys.get(potential_key), self._compute_derived_fields(fields_phys)

    def _predict_sample(
        self, cond: dict[str, Any], geom: dict[str, Any], axis: dict[str, Any], save_outputs: bool,
    ) -> InferenceResult:
        """Predict one resolved scalar axis sample, including physical postprocessing."""
        cond_vec = self._build_cond_vector(cond, axis)
        geom_ref, geom_ctx, structure = self._geometry(geom, axis)
        if self._case_structure_descriptor_dim:
            expected = self._case_descriptor_coord_grid_hash
            if expected is not None and hash_array(geom_ctx.coord_grid) != expected:
                raise ValueError("geom.structure_npz: the base coordinate grid differs from fitted descriptors")
            descriptor = build_case_structure_descriptor(
                self.structure_descriptor_profile_effective, geom_ctx, structure,
                case_id=Path(geom_ref["structure_npz"]).name,
                expected_feature_names=self._case_descriptor_feature_names,
            )
            if descriptor.vector.size != self._case_structure_descriptor_dim:
                raise ValueError("geom.structure_npz descriptor dimension differs from checkpoint")
            cond_vec = np.concatenate((cond_vec, descriptor.vector)).astype(np.float32)
        elif self._descriptor_dim:
            cond_vec = np.concatenate((cond_vec, self._descriptor_vector(geom_ref, geom_ctx))).astype(np.float32)
        raw_pred = predict_fields(
            self.model, cond_vec, geom_ctx, feature_builder=self.feature_builder,
            case_structure=structure if self._uses_case_spatial_features else None,
        )
        fields_model, fields_phys, potential_field, derived = self._postprocess_fields(
            raw_pred=raw_pred,
            geom_ctx=geom_ctx,
            cond_vec=cond_vec,
        )
        qoi, band_mask, op_inputs, bo_cfg = compute_inference_qoi(
            fields_phys=fields_phys,
            geom_ctx=geom_ctx,
            ood_cfg=self.ood_cfg,
            target_role_schema=self.target_role_schema,
            resolve_boundary_operator_inputs=self._resolve_boundary_operator_inputs,
        )
        if geom_ctx.domain_kind == "all_domain":
            band_mask = np.zeros_like(geom_ctx.mask_plasma)
            op_inputs = None
        diagnostics, diagnostics_maps = collect_inference_diagnostics(
            fields_phys=fields_phys,
            geom_ctx=geom_ctx,
            potential_field=potential_field,
            band_mask=band_mask,
            op_inputs=op_inputs,
            bo_cfg=bo_cfg,
            include_maps=diagnostics_maps_enabled(self.ood_cfg),
            permittivity_available=geom_ctx.permittivity_source == "provided",
            physics_enabled=bool((self.ood_cfg.get("physics") or {}).get("enabled", True)),
        )
        if "structure_sha256" in geom_ref:
            diagnostics["structure_sha256"] = geom_ref["structure_sha256"]

        case_key = self._case_key(cond=cond, axis=axis, geom=geom_ref)
        geometry = {
            "coord_grid": np.asarray(geom_ctx.coord_grid),
            "mask_plasma": np.asarray(geom_ctx.mask_plasma),
            "distance_any": np.asarray(geom_ctx.distance_any),
            **{name: np.asarray(values) for name, values in geom_ctx.regions.items()
               if np.asarray(values).shape == geom_ctx.mask_plasma.shape},
        }
        metadata = {
            **self.result_metadata,
            "cond": dict(cond), "geom": dict(geom_ref), "axis": dict(axis),
            "axis_schema": self.axis_schema.to_dict(),
            "domain_kind": getattr(geom_ctx, "domain_kind", "plasma"),
            "coordinate_source": geom_ctx.coord_source,
        }
        result = InferenceResult(
            fields_model=fields_model,
            fields_phys=fields_phys,
            derived=derived,
            qoi=qoi,
            diagnostics=diagnostics,
            case_key=case_key,
            geometry=geometry,
            metadata=metadata,
        )
        if save_outputs:
            result.artifacts = write_single_run_outputs(self.store, result, diagnostics_maps)
        return result

    def predict_batch(self, cases: list[InferenceCase]) -> list[dict[str, Any]]:
        """Save an ordered set of cases without retaining each full field in memory."""
        if not cases:
            raise ValueError("predict_batch requires a nonempty list of cases")
        rows = []
        for case in cases:
            result = self._predict(cond=case.cond, geom=case.geom, axis=case.axis, save_outputs=True)
            rows.append(case_summary_row(role="batch", case_id=case.case_id, result=result))
        write_batch_summary(self.store, rows)
        write_case_index(self.store.root, rows)
        return rows

    def optimize(
        self,
        space: dict[str, tuple[float, float]],
        geom_space: dict[str, tuple[float, float]] | None,
        n_trials: int,
        geom: dict[str, Any],
        axis: dict[str, Any],
        seed: int = 0,
        backend: str = "random",
        backend_cfg: dict[str, Any] | None = None,
        objective_cfg: dict[str, Any] | None = None,
        constraints_cfg: Any = None,
        output_cfg: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        generate = self._can_generate_structure and (geom_space or "geom_param" in geom)
        if (self.requires_case_structure and not generate) or "structure_npz" in geom:
            raise ValueError("inference.optimize does not support case-specific structure; use single or batch inference")
        if geom_space:
            if self.input_mode == TABLE_ONLY:
                raise ValueError("runtime.input_mode=table_only does not allow inference.optimize.geom_space")
            if self.provider_mode_effective != PROVIDER_MODE_PARAMETRIC_PARTS:
                raise ValueError("inference.optimize.geom_space requires provider_mode=parametric_parts")
        saved_rows = {}

        def predict(**request: Any) -> InferenceResult:
            result = self._predict(**request)
            if result.artifacts:
                saved_rows[result.case_key] = case_summary_row(role="optimization", case_id="", result=result)
            return result

        result = optimize(
            predict,
            space=space,
            geom_space=geom_space,
            n_trials=n_trials,
            geom_ref=geom,
            axis=axis,
            seed=seed,
            backend=backend,
            backend_cfg=backend_cfg,
            objective_cfg=objective_cfg,
            constraints_cfg=constraints_cfg,
            output_cfg=output_cfg,
        )
        if result.output_cfg["save_fields"] == "top_k":
            ranked = sorted(
                (trial for trial in result.trials if np.isfinite(trial["objective_value"])),
                key=lambda trial: (not trial["feasible"], trial["objective_value"]),
            )
            artifacts = {}
            for trial in ranked:
                if trial["case_key"] in artifacts:
                    continue
                saved = predict(
                    save_outputs=True,
                    cond=trial["cond"], geom=trial_geometry(geom, trial["geom_param"]), axis=axis,
                )
                if saved.case_key != trial["case_key"]:
                    raise ValueError("inference.optimize.output.top_k replay produced a different case")
                artifacts[saved.case_key] = saved.artifacts
                if len(artifacts) == result.output_cfg["top_k"]:
                    break
            for trial in result.trials:
                if trial.get("case_key") in artifacts:
                    trial["artifacts"] = artifacts[trial["case_key"]]
        rows = []
        for index, trial in enumerate(result.trials):
            row = saved_rows.pop(trial.get("case_key"), None)
            if row is not None:
                row["case_id"] = f"optimization_trial_{index}"
                rows.append(row)
        write_case_index(self.store.root, rows)
        return write_optimization_outputs(
            self.store, result, seed=seed, n_trials=n_trials, geom_space_enabled=bool(geom_space),
        )
