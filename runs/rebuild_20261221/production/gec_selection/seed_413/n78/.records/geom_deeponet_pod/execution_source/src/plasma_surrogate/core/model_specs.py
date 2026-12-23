"""Canonical model capability specifications.

The project has several execution surfaces: training, inference, benchmarks,
checkpointing, and docs.  Keep stable model capabilities here so new model
families do not require editing scattered policy tables first.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from plasma_surrogate.core.input_modes import TABLE_ONLY, TABLE_PLUS_STRUCTURE


ADAPTER_AUTO = "auto"
ADAPTER_NONE = "none"
ADAPTER_GRID_PACK = "grid_pack"
ADAPTER_COORD_PACK = "coord_pack"
ADAPTER_DESCRIPTOR_BRANCH = "descriptor_branch"
ADAPTER_HYBRID_PACK_DESCRIPTOR = "hybrid_pack_descriptor"

ADAPTER_MODES: tuple[str, ...] = (
    ADAPTER_AUTO,
    ADAPTER_NONE,
    ADAPTER_GRID_PACK,
    ADAPTER_COORD_PACK,
    ADAPTER_DESCRIPTOR_BRANCH,
    ADAPTER_HYBRID_PACK_DESCRIPTOR,
)

PRODUCT_STATUS_FIRST_CLASS = "first_class"
PRODUCT_STATUS_EXPERIMENTAL = "experimental"

PRODUCT_CATEGORY_BASELINE = "baseline"
PRODUCT_CATEGORY_GRID_LOCAL = "grid_local"
PRODUCT_CATEGORY_SPECTRAL_OPERATOR = "spectral_operator"
PRODUCT_CATEGORY_COORDINATE_OPERATOR = "coordinate_operator"
PRODUCT_CATEGORY_POD_OPERATOR = "pod_operator"
PRODUCT_CATEGORY_EXPERIMENTAL_ARCHIVE = "experimental_archive"

PREDICTION_CONDITION = "condition"
PREDICTION_SPATIAL = "spatial"
PREDICTION_GEOMETRY = "geometry"


@dataclass(frozen=True)
class ModelSpec:
    """Static capabilities for one model id."""

    name: str
    family: str
    supported_input_modes: tuple[str, ...]
    allowed_adapter_modes: tuple[str, ...]
    auto_adapter_mode: str
    requires_structure_pack: bool = False
    requires_spatial_features: bool = False
    requires_scaled_spatial_features: bool = False
    grid_torch: bool = False
    mainline_geom_pack: bool = False
    product_status: str = PRODUCT_STATUS_EXPERIMENTAL
    product_category: str = PRODUCT_CATEGORY_EXPERIMENTAL_ARCHIVE
    prediction_inputs: str = PREDICTION_CONDITION
    backend: str = "torch"

    @property
    def training_lane(self) -> str:
        return "grid_torch" if self.grid_torch else self.family


def _global_model(name: str, *, backend: str = "torch") -> ModelSpec:
    return ModelSpec(
        name=name,
        family="global_mlp",
        supported_input_modes=(TABLE_ONLY,),
        allowed_adapter_modes=(ADAPTER_NONE, ADAPTER_AUTO),
        auto_adapter_mode=ADAPTER_NONE,
        backend=backend,
        product_status=PRODUCT_STATUS_FIRST_CLASS,
        product_category=PRODUCT_CATEGORY_BASELINE,
    )


def _grid_model(
    name: str, family: str, category: str = PRODUCT_CATEGORY_EXPERIMENTAL_ARCHIVE,
    *, adapter: str = ADAPTER_GRID_PACK, mainline: bool = True,
) -> ModelSpec:
    # Coordinate MLPs consume scaled spatial rows. Descriptor fusion is
    # available only for models that explicitly declare the hybrid adapter.
    experimental = category == PRODUCT_CATEGORY_EXPERIMENTAL_ARCHIVE
    return ModelSpec(
        name=name,
        family=family,
        supported_input_modes=(TABLE_PLUS_STRUCTURE,),
        allowed_adapter_modes=(adapter, ADAPTER_AUTO),
        auto_adapter_mode=adapter,
        requires_structure_pack=True,
        requires_spatial_features=True,
        requires_scaled_spatial_features=adapter == ADAPTER_COORD_PACK,
        grid_torch=True,
        mainline_geom_pack=mainline,
        prediction_inputs=PREDICTION_SPATIAL,
        product_status=PRODUCT_STATUS_EXPERIMENTAL if experimental else PRODUCT_STATUS_FIRST_CLASS,
        product_category=category,
    )


def _coordinate_mlp(name: str, category: str = PRODUCT_CATEGORY_EXPERIMENTAL_ARCHIVE) -> ModelSpec:
    return _grid_model(name, "coord_mlp", category, adapter=ADAPTER_COORD_PACK, mainline=False)


def _registered_models() -> tuple[ModelSpec, ...]:
    return (
        _global_model("global_mlp", backend="numpy"),
        _global_model("global_resmlp"),
        _global_model("global_densemlp"),
        ModelSpec(
            name="deeponet_pod",
            family="pod_deeponet",
            supported_input_modes=(TABLE_ONLY, TABLE_PLUS_STRUCTURE),
            allowed_adapter_modes=(
                ADAPTER_NONE, ADAPTER_DESCRIPTOR_BRANCH, ADAPTER_HYBRID_PACK_DESCRIPTOR, ADAPTER_AUTO,
            ),
            auto_adapter_mode=ADAPTER_NONE,
            product_status=PRODUCT_STATUS_FIRST_CLASS,
            product_category=PRODUCT_CATEGORY_POD_OPERATOR,
        ),
        _grid_model("unet", "unet", PRODUCT_CATEGORY_GRID_LOCAL, mainline=False),
        _grid_model("unetpp", "unetpp", PRODUCT_CATEGORY_GRID_LOCAL),
        _grid_model("unet_operator_v2", "unet_operator"),
        _grid_model("fno", "spectral", PRODUCT_CATEGORY_SPECTRAL_OPERATOR),
        _grid_model("ffno", "spectral", PRODUCT_CATEGORY_SPECTRAL_OPERATOR),
        _coordinate_mlp("coord_mlp_fourier"),
        _coordinate_mlp("coord_mlp_siren", PRODUCT_CATEGORY_COORDINATE_OPERATOR),
        _coordinate_mlp("coord_mlp_pod_residual"),
        _grid_model("u_no", "uno", PRODUCT_CATEGORY_SPECTRAL_OPERATOR),
        _grid_model("cno", "cno", PRODUCT_CATEGORY_SPECTRAL_OPERATOR),
        _grid_model("cno_operator_unet", "cno"),
        _grid_model(
            "geom_deeponet_siren", "geom_deeponet_siren", PRODUCT_CATEGORY_COORDINATE_OPERATOR,
            adapter=ADAPTER_HYBRID_PACK_DESCRIPTOR,
        ),
        ModelSpec(
            name="deeponet_plasma",
            family="deeponet_plasma",
            prediction_inputs=PREDICTION_GEOMETRY,
            supported_input_modes=(TABLE_PLUS_STRUCTURE,),
            # Set pooling uses the same local rows as the plasma operator,
            # without consuming a separate structure-descriptor artifact.
            allowed_adapter_modes=(ADAPTER_COORD_PACK, ADAPTER_AUTO),
            auto_adapter_mode=ADAPTER_COORD_PACK,
            requires_structure_pack=True,
            requires_spatial_features=True,
            product_status=PRODUCT_STATUS_FIRST_CLASS,
            product_category=PRODUCT_CATEGORY_COORDINATE_OPERATOR,
        ),
    )


MODEL_SPECS = {spec.name: spec for spec in _registered_models()}


def normalize_model_name(model_name: Any) -> str:
    name = str(model_name).strip().lower()
    if not name:
        raise ValueError("model_name must be a non-empty string")
    return name


def get_model_spec(model_name: Any) -> ModelSpec:
    name = normalize_model_name(model_name)
    try:
        return MODEL_SPECS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown model spec: {model_name!r}; known={sorted(MODEL_SPECS)}") from exc


def resolve_model_backend(model_name: Any, requested: Any = None) -> str:
    """Validate an explicit implementation request against the registered model."""

    spec = get_model_spec(model_name)
    backend = spec.backend if requested is None else str(requested).strip().lower()
    if backend != spec.backend:
        raise ValueError(f"models.{spec.name}.model_cfg.backend must be {spec.backend}; got {requested!r}")
    return backend


def model_names_by_product_status(status: str) -> tuple[str, ...]:
    status_norm = str(status).strip().lower()
    return tuple(name for name, spec in MODEL_SPECS.items() if spec.product_status == status_norm)


def model_names_by_product_category(category: str) -> tuple[str, ...]:
    category_norm = str(category).strip().lower()
    return tuple(name for name, spec in MODEL_SPECS.items() if spec.product_category == category_norm)


__all__ = [
    "ADAPTER_AUTO",
    "ADAPTER_COORD_PACK",
    "ADAPTER_DESCRIPTOR_BRANCH",
    "ADAPTER_GRID_PACK",
    "ADAPTER_HYBRID_PACK_DESCRIPTOR",
    "ADAPTER_MODES",
    "ADAPTER_NONE",
    "MODEL_SPECS",
    "ModelSpec",
    "PRODUCT_CATEGORY_BASELINE",
    "PRODUCT_CATEGORY_COORDINATE_OPERATOR",
    "PRODUCT_CATEGORY_EXPERIMENTAL_ARCHIVE",
    "PRODUCT_CATEGORY_GRID_LOCAL",
    "PRODUCT_CATEGORY_POD_OPERATOR",
    "PRODUCT_CATEGORY_SPECTRAL_OPERATOR",
    "PRODUCT_STATUS_EXPERIMENTAL",
    "PRODUCT_STATUS_FIRST_CLASS",
    "get_model_spec",
    "model_names_by_product_category",
    "model_names_by_product_status",
    "normalize_model_name",
    "resolve_model_backend",
]
