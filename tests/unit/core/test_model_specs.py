from __future__ import annotations

from plasma_surrogate.core.model_specs import (
    MODEL_SPECS,
    PRODUCT_CATEGORY_BASELINE,
    PRODUCT_CATEGORY_COORDINATE_OPERATOR,
    PRODUCT_CATEGORY_EXPERIMENTAL_ARCHIVE,
    PRODUCT_CATEGORY_GRID_LOCAL,
    PRODUCT_CATEGORY_POD_OPERATOR,
    PRODUCT_CATEGORY_SPECTRAL_OPERATOR,
    PRODUCT_STATUS_EXPERIMENTAL,
    PRODUCT_STATUS_FIRST_CLASS,
    model_names_by_product_category,
    model_names_by_product_status,
)


def test_spatial_input_capabilities_are_canonical_model_metadata() -> None:
    assert {name for name, spec in MODEL_SPECS.items() if spec.requires_spatial_features} == {
        "unet",
        "unetpp",
        "unet_operator_v2",
        "fno",
        "ffno",
        "coord_mlp_fourier",
        "coord_mlp_siren",
        "coord_mlp_pod_residual",
        "u_no",
        "cno",
        "cno_operator_unet",
        "geom_deeponet_siren",
        "deeponet_plasma",
    }
    assert {name for name, spec in MODEL_SPECS.items() if spec.requires_scaled_spatial_features} == {
        "coord_mlp_fourier",
        "coord_mlp_siren",
        "coord_mlp_pod_residual",
    }


def test_first_class_model_catalog_is_explicit() -> None:
    assert set(model_names_by_product_status(PRODUCT_STATUS_FIRST_CLASS)) == {
        "global_mlp",
        "global_resmlp",
        "global_densemlp",
        "unet",
        "unetpp",
        "fno",
        "ffno",
        "u_no",
        "cno",
        "deeponet_plasma",
        "coord_mlp_siren",
        "geom_deeponet_siren",
        "deeponet_pod",
    }
    assert set(model_names_by_product_status(PRODUCT_STATUS_EXPERIMENTAL)) == {
        "unet_operator_v2",
        "coord_mlp_fourier",
        "coord_mlp_pod_residual",
        "cno_operator_unet",
    }


def test_first_class_model_categories_are_explicit() -> None:
    assert set(model_names_by_product_category(PRODUCT_CATEGORY_BASELINE)) == {
        "global_mlp",
        "global_resmlp",
        "global_densemlp",
    }
    assert set(model_names_by_product_category(PRODUCT_CATEGORY_GRID_LOCAL)) == {
        "unet",
        "unetpp",
    }
    assert set(model_names_by_product_category(PRODUCT_CATEGORY_SPECTRAL_OPERATOR)) == {
        "fno",
        "ffno",
        "u_no",
        "cno",
    }
    assert set(model_names_by_product_category(PRODUCT_CATEGORY_COORDINATE_OPERATOR)) == {
        "deeponet_plasma",
        "coord_mlp_siren",
        "geom_deeponet_siren",
    }
    assert set(model_names_by_product_category(PRODUCT_CATEGORY_POD_OPERATOR)) == {
        "deeponet_pod",
    }
    assert set(model_names_by_product_category(PRODUCT_CATEGORY_EXPERIMENTAL_ARCHIVE)) == {
        "unet_operator_v2",
        "coord_mlp_fourier",
        "coord_mlp_pod_residual",
        "cno_operator_unet",
    }
