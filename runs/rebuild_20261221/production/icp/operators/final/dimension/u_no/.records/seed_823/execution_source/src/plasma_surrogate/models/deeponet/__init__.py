"""DeepONet-style models (lazy exports to avoid import cycles)."""

from __future__ import annotations

from importlib import import_module

__all__ = [
    "DeepONetPlasmaOperatorTorch",
    "PODDeepONetTorch",
    "GeomDeepONetSIREN",
    "DeepONetPoissonHeadTorch",
    "BoundaryOperatorTorch",
]

_EXPORT_MAP = {
    "DeepONetPlasmaOperatorTorch": "plasma_surrogate.models.deeponet.plasma_operator_torch",
    "PODDeepONetTorch": "plasma_surrogate.models.deeponet.pod_deeponet_torch",
    "GeomDeepONetSIREN": "plasma_surrogate.models.deeponet.geom_deeponet_siren",
    "DeepONetPoissonHeadTorch": "plasma_surrogate.models.deeponet.poisson_head_torch",
    "BoundaryOperatorTorch": "plasma_surrogate.models.deeponet.boundary_operator_torch",
}


def __getattr__(name: str):
    module_name = _EXPORT_MAP.get(name)
    if module_name is None:
        raise AttributeError(name)
    module = import_module(module_name)
    return getattr(module, name)
