"""Field predictors and the data each architecture requires."""

import math
from itertools import product

import torch
from torch import nn
from torch.nn import functional as F

from . import evolution
from .blocks import frame_block, independent_frames, recompute
from .cell import CellCNN, prepare_cell, validate_cell
from .cno import CNO
from .data import (check_keys, check_scales, map_channels, map_shape, point_layout, point_weights,
                   require_names, vector)
from .grid import brackets, check_extent, interpolate_nodes, interpolation_nodes, section_grid, space_widths, tensor_weights
from .point_inputs import fit_points, point_groups, scaled_layout
from .pod import build_branch, field_basis, prepare_pod, validate_pod
from .projection import map_modes, project_maps, projection_block, variance_modes
from .rbf import RBF, prepare_rbf, validate_rbf
from .transforms import (fit_fields, fit_reference, input_measure, input_names, physical_fields,
                         standardize, standardized_channel, statistics, validate_residual, validate_transforms)
from .units import valid_unit

_WIDTH, _MODES = 24, 6

# Names sharing input preparation and grid constraints use the same family.
# Preserve this choice for saved predictors even if the description is retired.
_ARCHITECTURES = {
    "part_integral": ("dense", "Learned spatial integrals and cross-part interactions on one variable point set. 1D/2D/3D."),
    "gino": ("dense", "Local graph integrals through a regular Fourier grid. Fixed or case-specific sites in one frame. 1D/2D/3D."),
    "rigno": ("dense", "Multiscale regional graph, direct prediction at each time. Fixed or case-specific sites in one frame. 1D/2D/3D."),
    "gnot": ("dense", "Measure-weighted heterogeneous attention with co-located inputs. Grids and fixed or case-specific point sets. 1D/2D/3D."),
    "transolver3": ("grid", "Global state attention over all samples on a fixed grid, tiled for large fields. 1D/2D/3D."),
    "mlp": ("dense", "Dense frame regression on a fixed grid. Small grids and table inputs. 1D/2D/3D."),
    "vector": ("vector", "Scalar conditions and drive features directly to a fixed field. 1D/2D/3D."),
    "rbf": ("rbf", "Steady Gaussian kernel regression on fixed grids or sensors, optional affine input and POD. 1D/2D/3D."),
    "pod": ("pod", "Training-only POD and coefficient regression. Optional physical quadrature. 1D/2D/3D."),
    "unet": ("local", "Two-resolution convolution and skip connection. Local spatial inputs. 1D/2D/3D."),
    "cno": ("local", "Two-resolution convolution with band-limited hidden activations. Fixed uniform 2D grids."),
    "cell_cnn": ("cell", "Multiscale cell-centred CNN with optional positive integral and shape outputs. 2D only."),
    "film_unet": ("conditioned", "Residual U-Net conditioned by spatially constant feature channels. 1D/2D/3D."),
    "cell_fno": ("fourier", "Local interactions on fine cells and a volume-weighted coarse Fourier path. 1D/2D/3D."),
    "local_fno": ("fourier", "Fourier layers with directional local integrals on uniform cells. 1D/2D/3D."),
    "fno": ("fourier", "Fourier operator with pointwise path. Optional tucker_rank_fraction (TFNO). Grid residuals (PINO). 1D/2D/3D."),
    "ffno": ("fourier", "F-FNO with independent axial spectra and pointwise residual blocks. 2D/3D."),
    "uno": ("fourier", "U-shaped operator with fine and coarse Fourier layers and a skip connection. 1D/2D/3D."),
    "coordinate": ("points", "Global input encoding + smooth pointwise decoder. PINN spatial derivatives. 1D/2D/3D."),
    "deeponet": ("points", "Branch coefficients and a smooth coordinate basis for independent points. 1D/2D/3D."),
    "mionet": ("points", "Product of independent branch coefficients and a shared coordinate basis. 1D/2D/3D."),
    "multi_deeponet": ("points", "Separate feature encoders with pairwise interactions and independent queries. 1D/2D/3D."),
    "cnn_deeponet": ("points", "Convolution on one fixed input grid, independent point queries. 1D/2D/3D."),
    "transport_reaction": ("history", "Nonnegative cell transport, variable diffusion, conversion and drift. Uniform 1D/2D/3D cells."),
    "diffusion_reaction": ("history", "Closed diffusion, optional known rates and one learned source. Uniform 1D/2D/3D cells."),
    "periodic_step": ("history", "Learn periodic field evolution from initial_features and interval drives. Uniform 1D/2D grid and time step."),
    "gru": ("history", "Convolution and causal GRU over the requested trajectory, reset per case. 1D/2D/3D."),
    "conv_rnn": ("history", "Causal recurrence exchanging state with grid neighbours at each step. 1D/2D/3D."),
}

_EVOLUTION = {"periodic_step", *evolution.CELL_STEPS}
_SPATIAL = {"gino", "rigno", "part_integral"}
_POINT_SETS = _SPATIAL | {"gnot"}

MODELS = {kind: text for kind, (_, text) in _ARCHITECTURES.items() if text}

# Keep fit settings in training or validation reports. Older model.json files also contain them.
UPDATE_OPTIONS = {
    "epochs", "lr", "loss", "loss_measure", "every", "loss_scales", "gradient_length",
    "physics_weights", "physics_methods", "batch_size", "microbatch", "optimizer", "weight_decay",
    "schedule", "device", "loss_space", "loss_average",
}


def _family(options):
    kind = options["kind"]
    if kind not in _ARCHITECTURES:
        raise ValueError(f"unknown predictor {kind!r}")
    return _ARCHITECTURES[kind][0]


def input_form(options, method="field"):
    family = _family(options)
    if family == "pod":
        return "fixed" if method == "coefficients" else "dense"
    if family == "rbf":
        return "fixed"
    if family in {"local", "conditioned", "cell", "fourier"}:
        return "grid"
    return family


def _option_names(options, method="field"):
    """Return the accepted training keys and the keys needed to reconstruct the predictor."""
    kind = options["kind"]
    family = _family(options)
    form = input_form(options, method)
    common = {"kind", "features", "log_features", "log_targets"}
    fitted = set()
    if family == "rbf":
        common.update({"rank", "length_scale", "affine_input"})
        fitted.update({"matrix_shape", "spatial"})
        if options.get("spatial"):
            fitted.update({"weighted", "center_maps"})  # Map distances are evaluated at prediction too.
        return common | {"weighted", "ridge", "physics_weights"}, common | fitted
    common.update({"width", "asinh_targets", "precision", "internal_targets"})
    training = UPDATE_OPTIONS | {"internal_physics"}
    if kind in _EVOLUTION:
        common.add("initial_features")
        fitted.update({"time_step", "max_frames"})
    elif form in {"grid", "dense", "history"} and family not in {"cell", "pod"} and kind != "part_integral":
        common.add("residual_from")
    if kind in evolution.CELL_STEPS:
        common -= {"log_targets", "asinh_targets", "internal_targets"}
        common.add("diffusivity")
        if kind == "transport_reaction":
            common.update({"velocity", "reactions", "boundaries", "electrostatic", "integration"})
            fitted.add("cell_geometry")
        else:
            common.update({"source_ratio", "known_rates"})
        training.add("one_step")
    if form == "dense" and "projected" not in options:
        fitted.add("scalar_inputs")
    if kind in _POINT_SETS:
        fitted.add("point_frames")
    if kind in _SPATIAL:
        fitted.add("graph_layout")
    if kind == "gino":
        common.update({"latent_grid", "modes"})
    elif kind == "rigno":
        common.add("regions")
    elif kind == "transolver3":
        common.add("slices")
    elif family == "pod":
        common.update({"rank", "linear_axis", "feature_weights", "profile_step"})
        training.update({"weighted", "ridge", "variable_projection"})
        fitted.update({"active", "levels", "spatial"})
    elif family == "cell":
        common.update({"positive", "inventory", "pair_scale"})
        training.add("unscaled")
    elif family == "fourier":
        common.update({"modes", "center_field", "latent_grid"})
        if kind == "cell_fno":
            return common | training, common
        common.update({"padding", "even_x"})
        if kind == "fno":
            common.add("tucker_rank_fraction")
    elif family == "conditioned":
        common.add("condition")
    elif family == "points":
        common.add("volume_grid")
        if kind in {"cnn_deeponet", "multi_deeponet", "mionet"}:
            return common | training, common
        common.add("compact")
    if kind == "mlp" or family in {"points", "local", "fourier", "pod"}:
        common.add("input_rank")
        basis = options.get("input_basis")
        if basis in ("response", "variance"):
            training.add("input_basis")
        else:
            common.add("input_basis")
        if basis == "interaction":
            fitted.update({"map_rank", "interacting"})
        if family != "pod" and "input_rank" in options:
            fitted.add("projected")
    return common | training, common | fitted


def restoration_options(options, method):
    training, keys = _option_names(options, method)
    check_keys(options, keys | training, "saved model")
    saved = {k: v for k, v in options.items() if k in keys}
    if "internal_targets" in saved:
        saved["internal_targets"] = {k: {"unit": v["unit"]} for k, v in saved["internal_targets"].items()}
    return saved


def check_initialization(options, method, saved, data, *, preserve_mapping=False):
    """Require the same field operator. A fitted basis would change the meaning of its weights."""
    if method != "field" or _family(options) == "pod" or "input_rank" in options:
        raise ValueError("initialize_from needs field training without a fitted input or POD basis")
    prior = restoration_options(saved, method)
    if options["kind"] == prior["kind"] == "transport_reaction":
        # Learned rates depend on the spatial and temporal discretization used to fit them.
        from .transport import check_integration
        check_integration(prior)
        prior.setdefault("integration", "substep")
        options.setdefault("integration", prior["integration"])
        options["cell_geometry"] = prior.setdefault("cell_geometry", "mean")
    current = restoration_options(options, method)
    if current["kind"] == prior["kind"] in _EVOLUTION:
        # Each step shares its weights. Only the target training run fixes its horizon.
        if preserve_mapping and options["time_step"] != prior["time_step"]:
            # Compatible clocks may differ by rounding. Preserve the actual update interval.
            options["time_step"] = prior["time_step"]
            for pairs in data.values():
                for sample, _ in pairs:
                    evolution.check_history(options, sample)
        else:
            for sample, _ in data["train"]:
                evolution.check_step(prior, sample)
        for values in (prior, current):
            del values["time_step"], values["max_frames"]
    defaults = dict(width=_WIDTH, modes=_MODES, precision="float64", log_features=[], log_targets=[], asinh_targets=[])
    different = [k for k in current.keys() | prior.keys()
                 if current.get(k, defaults.get(k)) != prior.get(k, defaults.get(k))]
    if different:
        raise ValueError(f"initialize_from: incompatible model settings {sorted(different)}")


def trainable_frames(options):
    """Cell updates copy the known initial state. Other decoders can fit the first frame."""
    return slice(1, None) if options["kind"] in evolution.CELL_STEPS else slice(None)


def needs_basis_labels(options):
    """Model construction can require transformed labels independently of the loss."""
    return (_family(options) == "pod" or bool(options.get("center_field"))
            or options.get("input_basis") in ("response", "interaction"))


def output_units(spec, options, *, fitting=True):
    """The candidate can solve additional fields without publishing them."""
    targets = spec["targets"]
    internal = options.get("internal_targets", {})
    if not isinstance(internal, dict):
        raise ValueError("internal_targets must map names to unit and scale")
    require_names(internal, "internal targets")
    result = dict(targets)
    for k, entry in sorted(internal.items()):
        check_keys(entry, {"unit", "scale"}, "internal target")
        if (k in targets or k in spec.get("teachers", {}) or k in spec.get("units", {})
                or not valid_unit(entry.get("unit"))):
            raise ValueError(f"{k}: expected a distinct internal field with a unit")
        if fitting:
            check_scales({k: entry.get("scale")}, internal, "internal targets")
        result[k] = entry["unit"]
    return result


def needs_coordinates(form, terms):
    required = any(t.get("method") == "autograd" for t in terms)
    if required and form != "points":
        raise ValueError("autograd terms need a coordinate model; for mixed comparisons use grid "
                         "evaluation and physics_methods for coordinate training")
    return required


def _volume_output(options, spec):
    """Fix P in world coordinates before fitting any branch of the comparison."""
    methods = options.get("physics_methods", {})
    if isinstance(methods, dict) and "autograd" in methods.values():
        raise ValueError("autograd on a volume cannot serve as a surface derivative")
    if not isinstance(options["volume_grid"], str):
        raise ValueError("volume_grid needs the name of a 3D source grid")
    group = spec.get("map_grids", {}).get(options["volume_grid"], {})
    grid = group.get("grid", {})
    if ("surface" not in spec or "z" not in grid or options.get("internal_targets")
            or any(t.get("method") == "autograd" for t in spec.get("physics", []))):
        raise ValueError("volume_grid requires a 3D source and a surface without auxiliary or autograd terms")
    axes = {k: vector(grid[k], k, 2) for k in "xyz"}
    local = [vector(spec["grid"][k], k, 2) for k in "xy"]
    plane = spec["surface"]
    points, _, _ = section_grid(plane["origin"], plane["basis"], local, axes)
    return axes, brackets(axes, points)


def _validate_sources(options, family, spec, layouts, signature):
    """Check which spatial features can share the encoder's grid or point set."""
    kind = options["kind"]
    names = set(options["features"])
    external = names & layouts.keys()
    variable = point_groups(options["features"], layouts)
    if variable and kind not in _POINT_SETS:
        raise ValueError(f"{kind}: case-specific point inputs require gino, rigno, gnot or part_integral")
    if external and (family not in {"points", "dense", "rbf"} or options.get("compact")):
        raise ValueError(f"{kind}: separate map grids require rbf, a dense encoder or a point decoder without compact")
    if kind in {"multi_deeponet", "mionet"} and len(options["features"]) < 2:
        raise ValueError(f"{kind} requires at least two input features")
    if kind == "cnn_deeponet":
        maps = names - _scalar_names(signature)
        if not maps:
            raise ValueError("cnn_deeponet requires at least one spatial map")
        if external and not any(
            "grid" in group and maps.issubset(map_channels(group, spec.get("drives", {})))
            for group in spec["map_grids"].values()
        ):
            raise ValueError("cnn_deeponet requires all spatial features on one input grid, not point lists")
    return variable


def _validate_fourier(options, grid, ndim):
    """The latent grid can be smaller than the data grid, before extension and padding."""
    kind = options["kind"]
    axes = "xyz"[:ndim][::-1]
    shape = [len(grid[a]) for a in axes]
    size = options.get("latent_grid")
    if "latent_grid" in options and not (
        isinstance(size, list) and len(size) == ndim
        and all(type(n) is int and 2 <= n <= limit for n, limit in zip(size, shape))
    ):
        raise ValueError(f"latent_grid needs sizes in {axes} order within the original grid")
    if kind == "cell_fno" and (not size or size == shape or any(n % m for n, m in zip(shape, size))):
        raise ValueError("cell_fno needs latent_grid to divide each axis and reduce at least one")
    even = options.get("even_x", False)
    if type(even) is not bool:
        raise ValueError("even_x must be boolean")
    if (size or even or kind == "local_fno") and "x_edges" not in grid:
        raise ValueError("local_fno, latent_grid and even_x require uniform cell centers and explicit faces")
    if not isinstance(options.get("center_field", False), (bool, list)):
        raise ValueError("center_field must be boolean or a list of scalar features")
    if kind == "ffno" and ndim == 1:
        raise ValueError("ffno requires a 2D or 3D grid")
    padding = options.get("padding", 0)
    if type(padding) is not int or padding < 0:
        raise ValueError("padding must be a nonnegative integer")
    if "tucker_rank_fraction" in options:
        fraction = options["tucker_rank_fraction"]
        if type(fraction) not in (int, float) or not 0 < fraction < 1:
            raise ValueError("tucker_rank_fraction must be a number between 0 and 1, exclusive")
        # Audit the actual retained band, including reflection and padding.
        size, modes = _fourier_grid(options, shape)
        _tucker_ranks(options.get("width", _WIDTH), _joint_modes(modes, size), fraction)


def validate(options, spec, layouts, signature, *, built=False, validation=()):
    """Check fitting or restoration constraints and return the selected variable point groups."""
    kind = options["kind"]
    if not built and kind not in MODELS:
        raise ValueError(f"select model kind from {list(MODELS)}")
    family = _family(options)
    ndim = sum(k in spec["grid"] for k in "xyz")
    groups = _validate_sources(options, family, spec, layouts, signature)
    if not built:
        training, _ = _option_names(options)
        check_keys(options, training, "model")
        if "volume_grid" in options:
            _volume_output(options, spec)
    for k in ("width", "rank", "input_rank"):
        value = options.get(k, 1)
        if type(value) is not int or value <= 0:
            raise ValueError(f"{k}: positive integer required")
    if kind in {"gnot", "transolver3"}:
        width = options.get("width", _WIDTH)
        minimum = 8 if kind == "gnot" else 4
        if width % 4 or width < minimum:
            raise ValueError(f"{kind}: width must be a multiple of four and at least {minimum}")
    if kind == "transolver3":
        slices = options.get("slices", 32)
        if type(slices) is not int or slices <= 0:
            raise ValueError("transolver3 requires a positive integer for slices")
    if kind == "cno" and ndim != 2:
        raise ValueError("cno requires a fixed 2D grid")
    # Explicit faces already require uniform cells and centered samples.
    if (family == "fourier" or kind in ("cno", "periodic_step")) and "x_edges" not in spec["grid"]:
        for key in "xyz"[:ndim]:
            spacing = torch.tensor(spec["grid"][key], dtype=torch.float64).diff()
            if not torch.allclose(spacing, spacing[0].expand_as(spacing), atol=0):
                raise ValueError(f"{kind.upper()} requires a uniform grid")
    if kind in _SPATIAL:
        from .graph import validate_graph
        ndim = validate_graph(options, spec, layouts, _scalar_names(signature), signature.get("point_dimensions", {}))
    if family == "fourier" or kind == "gino":
        modes = options.get("modes", _MODES)
        if type(modes) is int:
            modes = [modes] * ndim
        if not (isinstance(modes, list) and len(modes) == ndim and all(type(m) is int and m > 0 for m in modes)):
            raise ValueError(f"modes needs a positive integer or positive integers in {'xyz'[:ndim][::-1]} order")
    transformed = validate_transforms(options, spec["targets"], validation)
    if kind in _EVOLUTION:
        evolution.check_settings(options, spec, signature, ndim, built)
    if "residual_from" in options:
        # Fourier coarsening changes the input grid. A graph's latent grid is internal.
        if transformed or options.get("center_field") or "input_rank" in options or (
            family == "fourier" and "latent_grid" in options
        ):
            raise ValueError("residual_from requires original target units and unprojected input maps")
        validate_residual(options, spec, signature, layouts)
    if family == "rbf":
        validate_rbf(options)
    elif family == "cell":
        validate_cell(options, spec, transformed)
    elif family == "fourier":
        _validate_fourier(options, spec["grid"], ndim)
    elif family == "pod":
        validate_pod(options, spec)
    if type(options.get("compact", False)) is not bool:
        raise ValueError("compact must be boolean")
    bases = ("variance", "response", "interaction")
    if "input_basis" in options and (
        "input_rank" not in options or options["input_basis"] not in bases
    ):
        raise ValueError(f"input_basis requires input_rank and must be one of {bases}")
    if options.get("compact") and "input_rank" in options:
        raise ValueError("compact input cannot project maps")
    if family == "conditioned" or isinstance(options.get("center_field"), list):
        names = _condition_names(options, "grid")
        if (
            not isinstance(names, list)
            or not names
            or not all(isinstance(k, str) for k in names)
            or len(names) != len(set(names))
        ):
            raise ValueError("conditioning needs a nonempty list of distinct feature names")
        if set(names) - set(options["features"]):
            raise ValueError("condition must be among selected features")
    if type(options.get("weighted", False)) is not bool:
        raise ValueError("weighted must be a boolean")
    return groups


def _scalar_names(signature):
    return set(signature["conditions"]).union(signature.get("signal_features", ()))


def scalar_inputs(options, form, signature, ndim, layouts):
    """Resolve frame columns from fitted source types, never from one map's values."""
    if form not in {"dense", "points"}:
        return None
    names = options["features"]
    if "projected" in options:
        # Saved projections fix the exact split, including older projected signals.
        return [k for k in names if k not in options["projected"]]
    if options.get("compact"):
        return names  # Explicitly require even maps to be constant in space.
    if "scalar_inputs" in options:
        return options["scalar_inputs"]
    external = set(names) & layouts.keys()
    # Old archives without scalar_inputs must keep their fitted encoder widths.
    if ("signal_features" in signature and options.get("compact", True)
            and (form == "points" or ndim != 2 or external)):
        scalar = _scalar_names(signature)
        return [k for k in names if k in scalar]
    return signature["conditions"] if external else None


def check_query(options, sample, scalars):
    dtype = torch.float32 if options.get("precision") == "float32" else torch.float64
    for key in options.get("point_frames", {}):
        w = point_weights(sample.map_axes[key])
        if ((w / w.sum()).to(dtype) == 0).any():
            raise ValueError(f"{key}: point weight vanishes at the model precision")
    if options["kind"] in _EVOLUTION:
        evolution.check_history(options, sample)
    if sample.query_grid is None:
        return
    family = _family(options)
    if options["kind"] == "unet" and "input_rank" not in options:
        return
    # A fixed encoder grid is fine if it is independent of the requested grid.
    if (family == "points" and "volume_grid" not in options and scalars is not None
            and set(options["features"]) <= set(scalars) | sample.map_axes.keys()):
        return
    raise ValueError(f"{sample.id}: use unprojected unet or grid-independent coordinate inputs for a case grid")


def _condition_names(options, form):
    """The same columns must be spatially constant during fitting and prediction."""
    if form == "vector" or options.get("compact"):
        return options["features"]
    trend = options.get("center_field")
    return trend if isinstance(trend, list) else options.get("condition", ())


def _check_constant(sample, names):
    for k in names:
        v = sample.raw[k]
        if not torch.equal(v, v[(slice(None),) + (slice(0, 1),) * (v.ndim - 1)].expand_as(v)):
            raise ValueError(f"{sample.id}: {k} must be spatially constant")


def prepare_options(options, data, spec, *, layouts, validation):
    """Resolve how to fit a candidate independently of its input layout."""
    sample = data["train"][0][0]
    features = options["features"]
    groups = validate(options, spec, layouts, sample.signature, validation=validation)
    family = _family(options)
    method = "field"
    basis = options.get("input_basis")
    if basis in ("response", "interaction"):
        if sample.signature["timed"] or any(y.keys() != spec["targets"].keys() for _, y in data["train"]):
            raise ValueError("response projection needs steady cases with each training target")
        if any(s.query_grid is not None for s, _ in data["train"]):
            raise ValueError("response projection needs a common training target grid")
    if basis == "interaction":
        options["interacting"] = [j for j, k in enumerate(features) if k in sample.signature["conditions"]]
        if not options["interacting"] or "linear_axis" in options or options.get("feature_weights"):
            raise ValueError("interaction requires scalar conditions and no linear_axis or feature_weights")
    if family == "pod":
        method = prepare_pod(options, data, spec)
    elif family == "rbf":
        prepare_rbf(options, data, spec)
        method = "direct"
    elif family == "cell":
        prepare_cell(options, data, spec)
    form = input_form(options, method)
    if "input_rank" in options and form != "fixed":
        # Dense encoders replace spatial inputs. Grid encoders also keep a
        # local path, so invariant maps need not enter their global code.
        scalar = _scalar_names(sample.signature)
        names = [k for k in features if k not in scalar]
        if form == "grid":
            names = [k for k in names if any(
                not torch.equal(s.raw[k], sample.raw[k][:1].expand_as(s.raw[k])) for s, _ in data["train"]
            )]
        if not names:
            raise ValueError("input_rank requires a varying input map")
        options["projected"] = names
    elif form == "dense":
        scalar = _scalar_names(sample.signature)
        options["scalar_inputs"] = [k for k in features if k in scalar]
    if options.get("center_field"):
        for key in spec["targets"]:
            if not any(key in y and torch.isfinite(y[key]).any() for _, y in data["train"]):
                raise ValueError(f"{key}: center_field needs grid observations")
    if form == "history" and (
        not sample.signature["timed"] or not any(len(s.t) > 1 for s, _ in data["train"])
    ):
        raise ValueError(f"{options['kind']} requires at least one multi-frame training trajectory")
    if options["kind"] in _EVOLUTION:
        if options["kind"] in evolution.CELL_STEPS and any(len(s.t) < 2 for s, _ in data["train"]):
            raise ValueError(f"{options['kind']} needs an interval in each training trajectory")
        evolution.fit_clock(options, data["train"])
    if groups:
        fit_points(options, data["train"], groups)
        if options["kind"] in _SPATIAL:
            from .graph import fit_graph
            fit_graph(options, spec, data["train"])
    scalars = scalar_inputs(options, form, sample.signature, len(sample.axes), layouts)
    constant = _condition_names(options, form)
    for pairs in data.values():
        for s, _ in pairs:
            _check_constant(s, constant)
            check_query(options, s, scalars)
    return method


def fit_statistics(training, physical, *, options, spec):
    """Resolve input and output scaling requirements before fitting moments."""
    raw, zero_origin, scalar_sites = set(), set(), set()
    family = _family(options)
    if options["kind"] == "transport_reaction":
        from .transport import physical_inputs
        raw = physical_inputs(options)
        zero_origin.update(physical)
    elif options["kind"] == "diffusion_reaction":
        # Initial fields use the target affine map. Diffusivities stay in m²/s.
        raw.update(options["initial_features"])
        raw.update(options["diffusivity"])
    elif family == "cell":
        inventory = options.get("inventory", ())
        zero_origin.update(inventory, options.get("positive", ()))
        raw.update(options.get("unscaled", ()))
        masks = spec.get("masks", {})
        raw.update(masks[k] for k in inventory if k in masks)
    elif family == "rbf":
        scalar_sites = set(options["features"]).difference(options["spatial"])
    return statistics(training, physical, options=options, spec=spec,
                      raw=raw, zero_origin=zero_origin, scalar_sites=scalar_sites)


class FullGrid(nn.Module):
    def __init__(self, inputs, k, spatial, width, rank=0, *, fitted=None):
        super().__init__()
        self.shape = (k, *spatial)
        d = math.prod(self.shape)
        self.fit = nn.Sequential(
            nn.Flatten(),
            nn.Linear(inputs, width),
            nn.Tanh(),
            nn.Linear(width, rank or d),
        )
        # Reuse the fitted POD buffers. Only restoration needs empty placeholders.
        center, basis = fitted if fitted is not None else (torch.zeros(d), torch.zeros(rank, d))
        self.register_buffer("basis", basis)
        self.register_buffer("center", center)

    def forward(self, z):
        result = self.fit(z)
        if len(self.basis):
            result = self.center + result @ self.basis
        return result.reshape(-1, *self.shape)


def _working_rows(like, elements):
    """Fit complete rows in about 16 MiB per temporary array."""
    return max(1, (16 << 20) // (elements * like.element_size()))


def _point_fields(decode, code, points):
    """Encode each frame once. Only independent queries can be split this way."""
    queries = points.flatten(1, -2)
    block = _working_rows(code, len(code) * code.size(-1))
    if queries.size(1) <= block:
        fields = decode(code, queries)
    else:
        fields = torch.cat([recompute(decode, code, q) for q in queries.split(block, dim=1)], dim=-1)
    return fields.unflatten(-1, points.shape[1:-1])


class Coordinate(nn.Module):
    def __init__(self, inputs, k, ndim, width):
        super().__init__()
        self.encode = nn.Sequential(nn.Flatten(), nn.Linear(inputs, width), nn.Tanh())
        self.decode = nn.Sequential(
            nn.Linear(width + ndim + 1, width),
            nn.Tanh(),
            nn.Linear(width, width),
            nn.Tanh(),
            nn.Linear(width, k),
        )

    def _decode(self, code, points):
        condition = code[:, None, :].expand(-1, points.size(1), -1)
        return self.decode(torch.cat([condition, points], dim=-1)).movedim(-1, 1)

    def forward(self, z, points):
        return _point_fields(self._decode, self.encode(z), points)


class ConvEncoder(nn.Module):
    """Encode neighbouring map values before mixing them with conditions and clocks."""

    def __init__(self, scalars, maps, shape, width):
        super().__init__()
        self.scalars = scalars
        self.shape = (maps, *shape)
        conv = _CONV[len(shape) - 1]
        pool = (nn.AdaptiveAvgPool1d, nn.AdaptiveAvgPool2d, nn.AdaptiveAvgPool3d)[len(shape) - 1]
        channels = max(1, width // 3)
        coarse = tuple((n + 3) // 4 for n in shape)
        self.local = nn.Sequential(
            conv(maps, channels, 3, padding=1), nn.SiLU(),
            conv(channels, channels, 3, padding=1), nn.SiLU(),
            pool(coarse), nn.Flatten(),
        )
        self.size = scalars + channels * math.prod(coarse)

    def forward(self, z):
        maps = z[:, self.scalars:].unflatten(1, self.shape)
        return torch.cat((z[:, :self.scalars], self.local(maps)), dim=1)


class BranchFusion(nn.Module):
    """Independent feature codes and their summed pair products, in one pass."""

    def __init__(self, sizes, width):
        super().__init__()
        self.sizes = sizes
        self.branches = nn.ModuleList(nn.Linear(n, width) for n in sizes)
        self.size = width * (len(sizes) + 1)

    def forward(self, z):
        codes = []
        total = pairs = 0.
        for branch, column in zip(self.branches, z.split(self.sizes, dim=1)):
            code = F.silu(branch(column))
            pairs = pairs + total * code
            total = total + code
            codes.append(code)
        return torch.cat([*codes, pairs / math.sqrt(math.comb(len(codes), 2))], dim=1)


def _dense_branch(encoder, inputs, k, width, *, factors=1):
    hidden = nn.Linear(inputs, width)
    out = nn.Linear(width, k * width)
    if factors > 2:
        # Preserve the two-input product. For longer products, start closer
        # to one and scale the variance of each factor inversely with count.
        ratio = 2 / factors
        with torch.no_grad():
            out.weight.mul_(math.sqrt(ratio))
            out.bias.mul_(math.sqrt(ratio)).add_(1 - ratio)
    return nn.Sequential(encoder, hidden, nn.Tanh(), out, nn.Unflatten(1, (k, width)))


class ProductBranch(nn.Module):
    """Low-rank MIONet. Each feature has its own factors for each output."""

    def __init__(self, sizes, k, width):
        super().__init__()
        self.sizes = sizes
        self.branches = nn.ModuleList(
            _dense_branch(nn.Flatten(), n, k, width, factors=len(sizes)) for n in sizes
        )

    def forward(self, z):
        factors = [f(x) for f, x in zip(self.branches, z.split(self.sizes, dim=1))]
        return torch.stack(factors).prod(dim=0)


class DeepONet(nn.Module):
    """One set of coefficients per frame and field, with a shared pointwise basis."""

    def __init__(self, branch, k, ndim, width):
        super().__init__()
        self.branch = branch
        self.trunk = nn.Sequential(nn.Linear(ndim + 1, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh())
        self.bias = nn.Parameter(torch.zeros(k))

    def _decode(self, code, points):
        return torch.bmm(code, self.trunk(points).transpose(1, 2)) + self.bias[:, None]

    def forward(self, z, points):
        return _point_fields(self._decode, self.branch(z), points)


_CONV = (nn.Conv1d, nn.Conv2d, nn.Conv3d)


def _pool(z, step=2):
    pool = (F.avg_pool1d, F.avg_pool2d, F.avg_pool3d)[z.ndim - 3]
    return pool(z, step, ceil_mode=True)


def _resize(z, size, *, antialias=False):
    if antialias and len(size) != 2:
        # PyTorch's antialiased linear kernel is 2D. Apply it separably
        # to rows along each spatial axis, leaving batch and channels intact.
        for i, n in enumerate(reversed(size), 1):
            rows = z.movedim(-i, -1)
            if rows.size(-1) != n:
                flat = rows.reshape(-1, 1, 1, rows.size(-1))
                small = F.interpolate(flat, size=(1, n), mode="bilinear", align_corners=False, antialias=True)
                z = small.reshape(*rows.shape[:-1], n).movedim(-1, -i)
        return z
    mode = ("linear", "bilinear", "trilinear")[len(size) - 1]
    return F.interpolate(z, size=size, mode=mode, align_corners=False, antialias=antialias)


def _grid_channels(z):
    return _working_rows(z, math.prod(z.shape[2:]))


def _fine_grid(encode, z, width):
    # Hold the skip connection, but not all the activations that produced it.
    return recompute(encode, z) if width > _grid_channels(z) else encode(z)


class UNet(nn.Module):
    def __init__(self, c, k, width, ndim):
        super().__init__()

        conv = _CONV[ndim - 1]

        def block(i):
            return nn.Sequential(
                conv(i, width, 3, padding=1),
                nn.GELU(),
                conv(width, width, 3, padding=1),
                nn.GELU(),
            )

        self.local = block(c)
        self.coarse = block(width)
        self.out = nn.Sequential(block(width * 2), conv(width, k, 1))

    def forward(self, z):
        fine = _fine_grid(self.local, z, self.local[0].out_channels)
        low = self.coarse(_pool(fine))
        up = _resize(low, fine.shape[2:])
        return self.out(torch.cat([fine, up], dim=1))


def _local_basis(grid, shape):
    """Linear radial hats at the center and in the signed axial directions."""
    # Work in array order on the operator grid, before padding or reflection.
    faces = [grid[a + "_edges"] for a in reversed("xyz"[:len(shape)])]
    steps = [(float(e[-1]) - float(e[0])) / n for e, n in zip(faces, shape)]
    # Truncate the physical ball at three offsets per axis on thin cells.
    # This bounds work even if the cell aspect ratio is very large.
    axes = []
    for step in steps:
        h = (step / max(steps)) / 1.2  # First radial peak in units of the widest cell.
        reach = 3 if 3 * h < 2 else 2
        axes.append(torch.arange(-reach, reach + 1, dtype=torch.float64) * h)
    delta = torch.stack(torch.meshgrid(*axes, indexing="ij"))
    r = delta.norm(dim=0)
    center = (1 - r).relu()
    shell = torch.minimum(r, (2 - r).relu())
    directions = torch.cat((delta, -delta)).relu()
    length = delta.abs().sum(0)
    directions /= length.masked_fill(length == 0, 1)
    basis = torch.cat((center[None], shell * directions))
    # The constant Cartesian cell volume cancels in each normalized integral.
    return basis / basis.sum(tuple(range(1, basis.ndim)), keepdim=True)


class LocalIntegral(nn.Module):
    """Combine the basis first, then apply a zero-extended convolution."""

    def __init__(self, width, basis):
        super().__init__()
        self.register_buffer("basis", basis, persistent=False)
        self.weight = nn.Parameter(torch.empty(width, width, len(basis)))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.conv = (F.conv1d, F.conv2d, F.conv3d)[basis.ndim - 2]

    def forward(self, z):
        kernel = (self.weight @ self.basis.flatten(1)).unflatten(-1, self.basis.shape[1:])
        if z.device.type == "cpu" and z.dtype == torch.float64:
            # CPU double convolution can expand every patch. Limit that
            # workspace by slicing the first axis with its full halo.
            plane = len(z) * math.prod(z.shape[3:]) * kernel[0].numel() * z.element_size()
            block = max(1, (64 << 20) // plane)
            if block < z.size(2):
                halo, *pad = [n // 2 for n in kernel.shape[2:]]
                padded = F.pad(z, (0, 0) * len(pad) + (halo, halo))
                return torch.cat([
                    self.conv(padded[:, :, i:i + block + 2 * halo], kernel, padding=(0, *pad))
                    for i in range(0, z.size(2), block)
                ], dim=2)
        return self.conv(z, kernel, padding="same")


def _fourier_grid(options, spatial):
    dims = list(options.get("latent_grid", spatial))
    if options.get("even_x"):
        dims[-1] *= 2
    modes = options.get("modes", _MODES)
    size = tuple(n + 2 * options.get("padding", 0) for n in dims)
    return size, [modes] * len(size) if isinstance(modes, int) else modes


def _joint_modes(modes, shape):
    # rfftn stores nonnegative x frequencies. Other axes have disjoint
    # [0, m) and [-m, 0) bands, even at Nyquist.
    signed = [min(m, n // 2) for m, n in zip(modes[:-1], shape[:-1])]
    return [*signed, min(modes[-1], shape[-1] // 2 + 1)]


def _tucker_ranks(width, modes, fraction):
    shape = (width, width, *modes)
    ranks = [math.ceil(fraction * n) for n in shape]
    if math.prod(ranks) + sum(n * r for n, r in zip(shape, ranks)) >= math.prod(shape):
        raise ValueError("tucker_rank_fraction does not reduce the effective Fourier weights")
    return ranks


class TuckerWeights(nn.Module):
    def __init__(self, regions, width, modes, fraction):
        super().__init__()
        shape = (width, width, *modes)
        ranks = _tucker_ranks(width, modes, fraction)
        self.core = nn.Parameter(torch.randn(regions, *ranks, 2) / width)
        self.factors = nn.ParameterList()
        for n, rank in zip(shape, ranks):
            # Unit complex row norms preserve the dense initial weight variance.
            factor = torch.randn(regions, n, rank, 2)
            factor /= torch.linalg.vector_norm(factor, dim=(-2, -1), keepdim=True)
            self.factors.append(nn.Parameter(factor))

    def forward(self, x, index):
        incoming, outgoing, *spatial = [torch.view_as_complex(f[index]) for f in self.factors]
        x = torch.einsum("bi...,ir->br...", x, incoming)
        kernel = torch.view_as_complex(self.core[index])
        # Each contraction moves the next mode from axis 2 to the end.
        for factor in spatial:
            kernel = torch.tensordot(kernel, factor, dims=([2], [1]))
        response = torch.einsum("br...,rs...->bs...", x, kernel)
        return torch.einsum("bs...,os->bo...", response, outgoing)


class AxialFourierLayer(nn.Module):
    def __init__(self, width, modes, shape):
        super().__init__()
        self.weights = nn.ParameterList(
            nn.Parameter(torch.randn(width, width, min(m, n // 2 + 1), 2) / width)
            for m, n in zip(modes, shape)
        )
        conv = _CONV[len(shape) - 1]
        self.mix = nn.Sequential(conv(width, 2 * width, 1), nn.GELU(), conv(2 * width, width, 1))

    def forward(self, z):
        # Each transform acts on the same input. All other axes index independent lines.
        total = 0
        for dim, weight in enumerate(self.weights, 2):
            lines = z.movedim(dim, -1)
            band = torch.fft.rfft(lines)[..., :weight.size(-2)].contiguous()
            mixed = torch.einsum("bi...m,iom->bo...m", band, torch.view_as_complex(weight))
            total = total + torch.fft.irfft(mixed, n=lines.size(-1)).movedim(-1, dim)
        # Only the pointwise expansion can be split without cutting a Fourier line.
        block = max(1, _grid_channels(z) * z.size(2) // (2 * z.size(1)))
        if block < z.size(2):
            return z + torch.cat([recompute(self.mix, part) for part in total.split(block, 2)], dim=2)
        return z + self.mix(total)


class FourierLayer(nn.Module):
    def __init__(self, width, modes, shape, basis=None, fraction=None):
        super().__init__()
        *signed, mx = _joint_modes(modes, shape)
        blocks = product(*[(slice(0, m), slice(-m, None)) for m in signed])
        self.regions = [(Ellipsis, *axes, slice(0, mx)) for axes in blocks]
        self.mx = mx
        self.tucker = None
        if fraction is None:
            self.weights = nn.Parameter(torch.randn(len(self.regions), width, width, *signed, mx, 2) / width)
        else:
            self.tucker = TuckerWeights(len(self.regions), width, [*signed, mx], fraction)
        self.skip = _CONV[len(shape) - 1](width, width, 1)
        self.local = LocalIntegral(width, basis) if basis is not None else None

    def forward(self, z):
        # Other axes never mix x frequencies. Transform only the retained
        # band there, then let irfft restore the omitted zeros and odd length.
        dims = tuple(range(2, z.ndim - 1))
        n, modes = z.size(-1), self.mx
        # Only the transforms outside the learned channel mixing are independent.
        # Copy the retained band so each full spectrum can be freed immediately.
        block = _grid_channels(z) if 4 * modes < n else z.size(1)
        # Preserve alignment of FFT inputs even when the grid has an odd number of points.
        block += block % 2
        if block < z.size(1):
            spectrum = torch.cat([torch.fft.rfft(v)[..., :modes].contiguous() for v in z.split(block, 1)], 1)
        else:
            spectrum = torch.fft.rfft(z)[..., :modes]
        if dims:
            spectrum = torch.fft.fftn(spectrum, dim=dims)
        out = torch.zeros_like(spectrum)
        for i, region in enumerate(self.regions):
            x = spectrum[region]
            if self.tucker is None:
                out[region] = torch.einsum("bi...,io...->bo...", x, torch.view_as_complex(self.weights[i]))
            else:
                out[region] = self.tucker(x, i)
        if dims:
            out = torch.fft.ifftn(out, dim=dims)
        if block < z.size(1):
            field = torch.cat([torch.fft.irfft(v, n=n) for v in out.split(block, 1)], 1)
        else:
            field = torch.fft.irfft(out, n=n)
        if self.local is not None:
            field = field + self.local(z)
        return F.gelu(field.add_(self.skip(z)))


class FiLMUNet(nn.Module):
    """Spatial encoding plus feature-wise affine conditioning at two resolutions."""

    def __init__(self, c, k, width, indices, ndim):
        super().__init__()
        conv = _CONV[ndim - 1]
        self.indices = indices
        self.spatial = [i for i in range(c) if i not in indices]
        self.project = conv(len(self.spatial), width, 1)
        self.modulate = nn.Sequential(
            nn.Linear(len(indices), width), nn.SiLU(), nn.Linear(width, 4 * width)
        )
        self.local = conv(width, width, 3, padding=1)
        self.coarse = conv(width, width, 3, padding=1)
        self.out = nn.Sequential(
            conv(2 * width, width, 3, padding=1), nn.GELU(), conv(width, k, 1)
        )

    def forward(self, z):
        factors = self.modulate(z.flatten(2)[:, self.indices, 0])
        a, b, c, d = factors.reshape(*factors.shape, *(1,) * (z.ndim - 2)).chunk(4, dim=1)

        def encode(v):
            x = self.project(v[:, self.spatial])
            return x + F.gelu((1 + a) * self.local(x) + b)

        fine = _fine_grid(encode, z, self.project.out_channels)
        low = _pool(fine)
        low = low + F.gelu((1 + c) * self.coarse(low) + d)
        up = _resize(low, fine.shape[2:])
        return self.out(torch.cat((fine, up), dim=1))


def _history(step, z, tau, width):
    """Keep each boundary state connected to its prefix, including the time increment."""
    dt = tau.diff(prepend=tau[:1])
    block = frame_block(z, width, z.shape[2:])
    if len(z) <= block:
        return step(z, dt, None)[0]
    if torch.is_grad_enabled():
        # Balance saved boundary states with the length replayed at once.
        block = max(block, math.isqrt(len(z)))
    state = None
    outputs = []
    for frames, elapsed in zip(z.split(block), dt.split(block)):
        values, state = recompute(step, frames, elapsed, state)
        outputs.append(values)
    return torch.cat(outputs)


class GridGRU(nn.Module):
    """Reset at each trajectory. Recur in time, sharing weights across grid locations."""

    def __init__(self, c, k, width, ndim):
        super().__init__()
        conv = _CONV[ndim - 1]
        self.encode = conv(c, width, 3, padding=1)
        self.gru = nn.GRU(width + 1, width)
        self.decode = conv(width, k, 3, padding=1)

    def forward(self, z, tau):
        return _history(self._step, z, tau, self.gru.hidden_size)

    def _step(self, z, dt, state):
        x = F.gelu(self.encode(z)).movedim(1, -1)
        seq = x.flatten(1, -2)
        dt = dt[:, None, None].expand(-1, seq.size(1), 1)
        states, state = self.gru(torch.cat((seq, dt), dim=2), state)
        return self.decode(states.reshape(x.shape).movedim(-1, 1)), state


class ConvRNN(nn.Module):
    """Causal grid state. Each update carries past inputs one cell farther per axis."""

    def __init__(self, c, k, width, ndim):
        super().__init__()
        conv = _CONV[ndim - 1]
        self.drive = conv(c + 1, width, 1)
        self.recurrent = conv(width, width, 3, padding=1, bias=False)
        self.decode = conv(width, k, 3, padding=1)

    def forward(self, z, tau):
        return _history(self._step, z, tau, self.recurrent.out_channels)

    def _step(self, z, dt, state):
        dt = dt.view(-1, 1, *([1] * (z.ndim - 2)))
        drive = self.drive(torch.cat((z, dt.expand_as(z[:, :1])), 1))
        if state is None:
            state = torch.zeros_like(drive[:1])
        outputs = []
        for frame in drive.split(1):
            state = F.gelu(frame + self.recurrent(state))
            outputs.append(self.decode(state))
        return torch.cat(outputs), state


class CellFNO(nn.Module):
    """Mix fields on their original cells before averaging for the Fourier path."""

    def __init__(self, c, k, width, shape, size, layer, spec):
        super().__init__()
        conv = _CONV[len(size) - 1]
        self.step = tuple(n // m for n, m in zip(shape, size))
        axes = (torch.tensor(spec["grid"][a], dtype=torch.float64) for a in "xyz"[:len(size)])
        factors = []
        for weights, step in zip(space_widths(spec, *axes), reversed(self.step)):
            # avg_pool includes the division by the number of fine cells.
            blocks = weights.reshape(-1, step)
            factors.append((blocks / blocks.mean(1, keepdim=True)).flatten())
        self.register_buffer("relative_volume", tensor_weights(*factors), persistent=False)
        self.lift = conv(c, 2 * width, 1)
        self.low = layer(size)
        self.out = nn.Sequential(conv(2 * width, width, 3, padding=1), nn.GELU(), conv(width, k, 1))

    def encode(self, z):
        a, b = self.lift(z).chunk(2, dim=1)
        return a * (1 + b)

    def forward(self, z):
        fine = _fine_grid(self.encode, z, self.lift.out_channels)
        coarse = _pool(fine * self.relative_volume, self.step)
        up = _resize(self.low(coarse), z.shape[2:])
        return self.out(torch.cat((fine, up), dim=1))


class UNO(nn.Module):
    """Two-resolution neural operator with a fine-scale skip path."""

    def __init__(self, c, k, width, shape, layer):
        super().__init__()
        conv = _CONV[len(shape) - 1]
        self.size = tuple(max(2, (n + 1) // 2) for n in shape)
        self.project = conv(c, width, 1)
        self.fine = layer(shape)
        self.low = layer(self.size)
        self.fusion = nn.Sequential(
            conv(2 * width, width, 1),
            layer(shape),
            conv(width, k, 1),
        )

    def forward(self, z):
        fine = _fine_grid(lambda x: self.fine(self.project(x)), z, self.project.out_channels)
        low = _resize(fine, self.size, antialias=True)
        up = _resize(self.low(low), z.shape[2:])
        return self.fusion(torch.cat((fine, up), dim=1))


def _map_size(axes, spatial):
    if axes and isinstance(axes.get("points"), str):
        return 0  # Case-specific columns travel with their positions, outside the fixed vector.
    return math.prod(map_shape(axes) if axes is not None else spatial)


def _columns(sample, stats, options, order, scalars=()):
    keys = input_names(sample)
    return [
        standardized_channel(sample, stats, options, i, keys[i],
                             vector=i >= len(sample.names) or keys[i] in scalars)
        for i in order
    ]


def _flat_columns(columns):
    if len(columns) == 1:
        return columns[0].flatten(1)
    return torch.cat([v.flatten(1) for v in columns], 1)


def _map_projection(options, spec, training, stats, indices, pixels):
    weighted = options.get("loss_measure") != "points"
    if training is None:
        return map_modes(None, training, options, spec, stats, pixels, weighted=weighted)

    names = options["projected"]
    # Only collapse a trajectory if every projected map broadcasts in time.
    counts, clocks = zip(*((1 if all(s.raw[k].stride(0) == 0 for k in names) else len(s.t), s.t)
                           for s, _ in training))
    if "latent_grid" in options:
        # Uniform latent cells have equal volume except along a radius.
        nx = options["latent_grid"][-1]
        wx = clocks[0].new_ones(nx)
        if spec.get("measure") == "axisymmetric":
            edges = spec["grid"]["x_edges"]
            faces = torch.linspace(edges[0], edges[-1], nx + 1, dtype=wx.dtype)
            wx = faces[1:] + faces[:-1]
        widths = [pixels // len(names)] * len(names)
        space = wx.repeat(pixels // nx)
        space /= space.sum()
    else:
        first = training[0][0]
        weights = [tensor_weights(*input_measure(first, spec, k)).flatten() for k in names]
        widths = list(map(len, weights))
        space = torch.cat([w / w.sum() for w in weights]) / len(weights)
        del weights, first

    def overlap(span, lengths):
        # Match the concatenated case and channel order used by the predictor.
        offset = 0
        for i, n in enumerate(lengths):
            lo, hi = max(offset, span.start), min(offset + n, span.stop)
            if lo < hi:
                yield i, slice(lo - offset, hi - offset), slice(lo - span.start, hi - span.start)
            offset += n
            if offset >= span.stop:
                break

    def read(rows, columns):
        out = space.new_empty(rows.stop - rows.start, columns.stop - columns.start)
        channels = list(overlap(columns, widths))
        for j, times, dst in overlap(rows, counts):
            sample = training[j][0]
            for k, region, dest in channels:
                source = sample.raw[names[k]][times]
                target = out[dst, dest]
                if not source.stride(0):
                    source = source[:1]
                if "latent_grid" in options:
                    # Before resampling, a single map can exceed the entire projected matrix.
                    step = len(target) if len(source) == 1 else projection_block(source[0])
                    for i in range(0, len(source), step):
                        v = standardize(source[i:i + step], stats, options, indices[k], names[k], sample.id)
                        target[i:i + step] = _resize(v[:, None], options["latent_grid"], antialias=True).flatten(1)[:, region]
                else:
                    # Restrict the leading spatial axis before flattening transposed maps.
                    plane = math.prod(source.shape[2:])
                    lo, offset = divmod(region.start, plane)
                    hi = 1 + (region.stop - 1) // plane
                    v = source[:, lo:hi].flatten(1)[:, offset:offset + target.size(1)]
                    target.copy_(standardize(v, stats, options, indices[k], names[k], sample.id))
        return out

    if options.get("input_basis", "variance") == "variance":
        return variance_modes(read, clocks, options, space, counts)
    maps = read(slice(0, sum(counts)), slice(0, pixels))
    return map_modes(maps, training, options, spec, stats, pixels, weighted=weighted, measure=space)


def _build_grid(options, shape, spec, training, stats):
    """Construct a spatial or history operator. Ordinary grids include the position channels."""
    c, k, *spatial = shape
    ndim = len(spatial)
    channels = c + ndim
    if "projected" in options:
        channels += options["input_rank"]
    width = options.get("width", _WIDTH)
    kind = options["kind"]
    if kind == "transolver3":
        from .transolver import Transolver
        return Transolver(channels, k, width, options.get("slices", 32))
    if kind == "unet":
        return UNet(channels, k, width, ndim)
    if kind == "cno":
        return CNO(channels, k, width, spatial, "x_edges" in spec["grid"])
    if kind == "cell_cnn":
        return CellCNN(channels, k, width, options, spec, stats)
    if kind == "film_unet":
        controls = [options["features"].index(name) for name in options["condition"]]
        return FiLMUNet(channels, k, width, controls, ndim)
    if kind == "periodic_step":
        return evolution.PeriodicStep(options["features"], options["initial_features"], k, width,
                                      spatial, _CONV[ndim - 1], _history)
    if kind == "transport_reaction":
        from .transport import TransportReaction
        if training is not None:
            options.setdefault("integration", "split")
            options.setdefault("cell_geometry", "faces")
        return TransportReaction(options, spec, width, stats, _history)
    if kind == "diffusion_reaction":
        return evolution.DiffusionReaction(options, spec["grid"], width, stats, _history)
    if kind == "gru":
        return GridGRU(channels, k, width, ndim)
    if kind == "conv_rnn":
        return ConvRNN(channels, k, width, ndim)
    if _family(options) != "fourier":
        raise ValueError(f"missing predictor construction for {kind!r}")

    size, modes = _fourier_grid(options, spatial)
    basis = _local_basis(spec["grid"], options.get("latent_grid", spatial)) if kind == "local_fno" else None

    def layer(resolution):
        if kind == "ffno":
            return AxialFourierLayer(width, modes, resolution)
        return FourierLayer(width, modes, resolution, basis, options.get("tucker_rank_fraction"))

    if kind == "cell_fno":
        # This operator receives fine cells and owns its coarse path.
        return CellFNO(channels, k, width, spatial, size, layer, spec)
    if kind == "uno":
        model = UNO(channels, k, width, size, layer)
    elif kind in {"fno", "local_fno", "ffno"}:
        conv = _CONV[ndim - 1]
        model = nn.Sequential(conv(channels, width, 1), layer(size), layer(size), conv(width, k, 1))
    else:
        raise ValueError(f"unsupported Fourier model {kind!r}")
    model.fourier_shape = size
    if "latent_grid" in options:
        model.output_size = tuple(spatial)
    return model


def _build_encoder(options, shape, spec, signature, layouts, scalars, maps, training, stats):
    """Size each input on its own support before choosing a field or independent point decoder."""
    c, k, *spatial = shape
    width = options.get("width", _WIDTH)
    kind = options["kind"]
    names = options["features"]
    if kind == "vector":
        return FullGrid(c, k, spatial, width)
    if "projected" in options:
        sizes = [1] * (c - len(maps)) + [options["input_rank"]]
    elif scalars is None:
        # Older archives stored the entire frame, including broadcast scalars.
        sizes = [math.prod(spatial)] * c
    else:
        sizes = [1 if name in scalars else _map_size(layouts.get(name), spatial) for name in names]
        sizes.extend([1] * (c - len(names)))  # The clock and optional elapsed time.

    if kind == "part_integral":
        from .graph import PartIntegral
        return PartIntegral(options, spec, layouts, sizes, spatial, width, k)
    if kind in {"gino", "rigno"}:
        from .graph import SpatialOperator
        fourier = None
        if kind == "gino":
            size, modes = _fourier_grid(options, spatial)
            fourier = size, nn.Sequential(FourierLayer(width, modes, size), FourierLayer(width, modes, size))
        return SpatialOperator(options, spec, layouts, sizes, scalars, spatial, width, k, fourier)
    if kind == "gnot":
        from .gnot import GNOT
        return GNOT(width, k, spatial, spec, layouts, options, sizes, scalars, signature.get("point_dimensions", {}))
    if kind in {"mlp", "pod"}:
        rank = options.get("rank", 0)
        fitted = None
        if kind == "pod" and training is not None:
            fitted = field_basis(training, spec, stats, options.get("weighted", False), rank)
            rank = options["rank"] = len(fitted[1])
        return FullGrid(sum(sizes), k, spatial, width, rank, fitted=fitted)

    dimension = 3 if "volume_grid" in options else len(spatial)
    if kind == "coordinate":
        return Coordinate(sum(sizes), k, dimension, width)
    if kind == "mionet":
        branch = ProductBranch(sizes, k, width)
    elif kind == "multi_deeponet":
        encoder = BranchFusion(sizes, width)
        branch = nn.Sequential(encoder, nn.Linear(encoder.size, k * width), nn.Unflatten(1, (k, width)))
    elif kind == "cnn_deeponet":
        axes = layouts.get(names[maps[0]])
        source = map_shape(axes) if axes else spatial
        encoder = ConvEncoder(c - len(maps), len(maps), source, width)
        branch = _dense_branch(encoder, encoder.size, k, width)
    elif kind == "deeponet":
        branch = _dense_branch(nn.Flatten(), sum(sizes), k, width)
    else:
        raise ValueError(f"unknown point decoder {kind}")
    return DeepONet(branch, k, dimension, width)


def build(options, shape, *, spec, signature, layouts, training=None, stats=None, method=None):
    """Restoration uses saved construction options and weights without training fields."""
    spec = dict(spec, targets=output_units(spec, options, fitting=training is not None))
    family = _family(options)
    if training is None:
        # Only saved POD decoders need the fitted support to distinguish their input.
        if family == "pod" and "spatial" in options:
            method = "coefficients"
        options = restoration_options(options, method)
        groups = validate(options, spec, layouts, signature, built=True)
    else:
        groups = point_groups(options["features"], layouts)

    form = input_form(options, method)
    c, _, *spatial = shape
    names = options["features"]
    scalars = scalar_inputs(options, form, signature, len(spatial), layouts)
    maps = []
    projection = None
    if "projected" in options:
        maps = [names.index(key) for key in options["projected"]]
        size = options.get("latent_grid", spatial)
        pixels = sum(_map_size(layouts.get(key), size) for key in options["projected"])
        projection = _map_projection(options, spec, training, stats, maps, pixels)
    elif options["kind"] == "cnn_deeponet":
        maps = [i for i, key in enumerate(names) if key not in scalars]
    center = options.get("center_field")
    reference = fit_reference(options, spec, shape[1:], training, stats) if center else {}

    if family == "rbf":
        model = RBF(options, shape, spec, layouts)
    elif form == "fixed":
        model = build_branch(options, shape, spec, training, stats)
    elif form in {"grid", "history"}:
        model = _build_grid(options, shape, spec, training, stats)
    else:
        model = _build_encoder(options, shape, spec, signature, layouts, scalars, maps, training, stats)

    order = range(c)
    if scalars is not None and (maps or projection is not None):
        # Both projected and convolutional encoders put clocks before the spatial maps.
        direct = [i for i in range(c) if i not in maps]
        order = direct + maps
        if projection is not None:
            model.scalar_count = len(direct)
            model.controls = [direct.index(i) for i in options.get("interacting", ())]
    if projection is not None:
        model.map_indices = maps
        for key, value in zip(("map_mean", "projection", "coupling"), projection, strict=True):
            model.register_buffer(key, value)
    model.point_groups = groups
    model.output_units = spec["targets"]
    model.input_form = form
    model.scalar_inputs = scalars
    model.frame_order = order
    if "volume_grid" in options:
        model.volume_axes, pairs = _volume_output(options, spec)
        model.volume_nodes, model.surface_stencil = interpolation_nodes(model.volume_axes, pairs)
    model.options = options
    model.condition_names = _condition_names(options, form)
    model = model.float() if options.get("precision") == "float32" else model.double()
    # Register the double precision reference after casting the network.
    for key, value in reference.items():
        model.register_buffer(key, value)
    if isinstance(center, list):
        model.controls = [names.index(key) for key in center]
    return model


def _position(axis, values=None):
    if values is None:
        values = axis
    return 2 * (values - axis[0]) / (axis[-1] - axis[0]) - 1


def _resize_radius(source, actual):
    """Include both weight placement and reduction error, only during search."""
    # A floating-point cell centre can move a tap across the edge of the
    # kernel. Locate its support in integer half-cell units instead. Apply
    # the same triangular kernel to the signed and absolute contributions.
    ref = torch.stack((source, source.abs()))
    steps = 0
    for axis, m in enumerate(reversed(actual.shape[2:]), 1):
        n = ref.size(-axis)
        if n == m:
            continue
        taps = (2 * n + m - 1) // m
        center = (2 * torch.arange(m)[:, None] + 1) * n
        idx = (center - m - 2 * n) // (2 * m) + 1 + torch.arange(taps)
        weight = (2 * n - (center - (2 * idx + 1) * m).abs()).clamp_min(0)
        weight[(idx < 0) | (idx >= n)] = 0
        weight = weight.to(ref)
        weight /= weight.sum(-1, keepdim=True)
        rows = ref.movedim(-axis, -1)
        ref = (rows[..., idx.clamp(0, n - 1)] * weight).sum(-1).movedim(-1, -axis)
        steps += taps + 1
    # The measured difference also covers casting to the predictor dtype.
    return (actual.to(source) - ref[0]).abs() + ref[1] * (steps * torch.finfo(source.dtype).eps)


def _grid_resolution(sample, source, grid):
    """Compare only the map channels replaced by a coarser input grid."""
    scalar = _scalar_names(sample.signature)
    maps = [i for i, name in enumerate(sample.names) if name not in scalar]
    if not maps:
        return None
    exact = [i for i in range(grid.size(1)) if i not in maps]
    values = grid[:, maps]
    width = _resize_radius(source[:, maps], values)
    return grid[:, exact], values.flatten(1), width.flatten(1)


def _frame_features(model, sample, stats):
    """Keep map columns separate from the clock until a fitted projection is applied."""
    form = model.input_form
    scalars = model.options["features"] if form == "vector" else model.scalar_inputs
    columns = _columns(sample, stats, model.options, model.frame_order, scalars or ())
    if model.point_groups:
        clouds = {}
        param = next(model.parameters())
        for key, indices in model.point_groups.items():
            layout = scaled_layout(sample.map_axes[key], model.options["point_frames"][key])
            values = torch.stack([columns[i] for i in indices], -1)
            clouds[key] = layout, values.to(param)
        fixed = [v for size, v in zip(model.sizes, columns, strict=True) if size]
        z = _flat_columns(fixed) if fixed else sample.t.new_empty(len(sample.t), 0)
        return z.to(param), clouds
    if model.scalar_inputs is not None:
        if not hasattr(model, "map_indices"):
            return (_flat_columns(columns),)
        n = model.scalar_count
        direct = _flat_columns(columns[:n]) if n else sample.t.new_empty(len(sample.t), 0)
        maps = columns[n:]
        if all(v.stride(0) == 0 for v in maps):
            maps = [v[:1] for v in maps]
        return direct, _flat_columns(maps)
    if form in {"grid", "history"}:
        # Stack coordinates with the features once, without copying the full space-time input.
        positions = [_position(x) for x in sample.axes.values()]
        columns.extend(torch.meshgrid(*reversed(positions), indexing="ij")[::-1])
    shape = (len(sample.t), *(1,) * len(sample.axes)) if form == "vector" else sample.shape
    return (torch.stack([v.expand(shape) for v in columns], dim=1),)


def frame_inputs(model, sample, stats, *, resolution=None):
    """Unbatched host data. Only independent frames may be stacked across cases."""
    _check_constant(sample, model.condition_names)
    form = model.input_form
    if model.options["kind"] in _EVOLUTION:
        return evolution.frames(sample, stats, model.options)
    features = _frame_features(model, sample, stats)
    if form not in {"grid", "history"}:
        return features
    z, = features
    if form == "history":
        # The normalized clock is already a spatially constant input.
        tau = z[:, input_names(sample).index("t")].flatten(1)[:, 0]
        return z, tau
    if not hasattr(model, "output_size"):
        return features
    grid = _resize(z, model.options["latent_grid"], antialias=True)
    if resolution is not None and grid.shape != z.shape:
        grid = grid.to(next(model.parameters()))
        # Extra coefficients derived from this grid carry no independent input.
        parts = _grid_resolution(sample, z, grid)
        if parts is not None:
            resolution.append(parts)
    return (grid,)


def query_inputs(model, sample, stats, *, derivatives=False, points=None):
    """Coordinates for independent point decoders, shared on a fixed steady grid."""
    if model.input_form != "points":
        return (), None
    axes = getattr(model, "volume_axes", sample.axes)
    # Differentiate on the equation clock, even if only the requested
    # coordinates are passed through the pointwise decoder.
    support = sample.physics_sample if derivatives else None
    if points is not None:
        q = point_layout({"points": points})["points"]
        if q.shape[1] != len(axes):
            raise ValueError("specify physical positions [N, d] in m")
        for axis, v in zip(axes.values(), q.unbind(1)):
            check_extent(axis, v)
    else:
        q = getattr(model, "volume_nodes", None)

    # Normalize shared axes before broadcasting. For spatial autograd each
    # query needs its own independent physical coordinates instead.
    space = list(axes.values()) if q is None else q.unbind(1)
    if not derivatives:
        space = [_position(axis, v) for axis, v in zip(axes.values(), space)]
    if q is None:
        space = torch.meshgrid(*reversed(space), indexing="ij")[::-1]
    t = (support or sample).t.reshape(-1, *(1,) * space[0].ndim)
    coords = None
    if derivatives:
        grid = torch.broadcast_tensors(*space, t)
        coords = {k: v.clone().requires_grad_() for k, v in zip((*axes, "t"), grid)}
        xyz = coords if support is None else {k: v[support.requested] for k, v in coords.items()}
        t = xyz["t"]
        space = [_position(axis, xyz[k]) for k, axis in axes.items()]
    if sample.signature["timed"]:
        i = input_names(sample).index("t")
        tau = (t - stats["in_mean"][i]) / stats["in_std"][i]
    else:
        tau = t * 0
    return (torch.stack(torch.broadcast_tensors(*space, tau), dim=-1),), coords


def prepare_frames(model, inputs, resolution=None):
    """Apply the predictor's precision and fixed projection before comparison or execution."""
    if model.point_groups:
        return inputs
    param = next(model.parameters())
    args = tuple(x.to(param) for x in inputs)
    if not hasattr(model, "map_indices"):
        return args
    if model.scalar_inputs is not None:
        direct, maps, *rest = args
        controls = direct[:, model.controls] if model.coupling is not None else None
        code = project_maps(model, maps, controls, resolution, direct=direct)
        return (torch.cat((direct, code), 1), *rest)
    x, *rest = args
    controls = x[:, model.options["interacting"]].flatten(2)[..., 0] if model.coupling is not None else None
    code = project_maps(model, x[:, model.map_indices].flatten(1), controls)
    grid = code.view(*code.shape, *(1,) * (x.ndim - 2)).expand(-1, -1, *x.shape[2:])
    return (torch.cat((x, grid), 1), *rest)


def prediction_block(model, sample):
    """Bound dense grids and point queries before stacking their input channels."""
    if model.input_form not in {"grid", "points"}:
        return len(sample.t)
    width = max(model.options.get("width", _WIDTH), len(sample.names) + 1 + len(sample.axes))
    if model.input_form == "points":
        sites = len(model.volume_nodes) if hasattr(model, "volume_nodes") else math.prod(sample.shape[1:])
        return _working_rows(sample.t, sites * width)
    return frame_block(sample.t, width, sample.shape[1:])


def model_inputs(model, sample, stats, *, derivatives=False, points=None, resolution=None):
    if model.input_form == "fixed":
        if resolution is not None and hasattr(model, "projection"):
            return (model.encode(sample, stats, resolution),), None
        return (model.encode(sample, stats),), None
    inputs = frame_inputs(model, sample, stats, resolution=resolution)
    queries, coords = query_inputs(model, sample, stats, derivatives=derivatives, points=points)
    return prepare_frames(model, (*inputs, *queries), resolution), coords


def _fourier_output(model, z):
    even = model.options.get("even_x")
    if even:
        z = torch.cat((z, z.flip(-1)), dim=-1)
    if p := model.options.get("padding", 0):
        ndim = z.ndim - 2
        z = model(F.pad(z, (p, p) * ndim))[(Ellipsis,) + (slice(p, -p),) * ndim]
    else:
        z = model(z)
    if even:
        # Complex Fourier weights need not preserve parity. Project back
        # to the even subspace before returning the original half-domain.
        left, right = z.chunk(2, dim=-1)
        z = (left + right.flip(-1)) * .5
    if hasattr(model, "output_size"):
        z = _resize(z, model.output_size)
    return z


def forward_frames(model, args):
    if model.input_form == "grid":
        frames, = args
        shape = getattr(model, "fourier_shape", None)

        def evaluate(x):
            return _fourier_output(model, x) if shape else model(x)

        z = independent_frames(evaluate, frames, model.options.get("width", _WIDTH), shape or frames.shape[2:])
    else:
        z = model(*args)
    if hasattr(model, "trend"):
        amplitude = args[0].flatten(2)[:, model.controls, 0].to(model.trend) @ model.trend.T
        z = (z + amplitude.reshape(*amplitude.shape, *(1,) * (z.ndim - 2))) * model.response
    return z + model.reference if hasattr(model, "reference") else z


def network_fields(model, args, stats, *, raw=None, volume=False):
    native = fit_fields(forward_frames(model, args).to(stats["scale"]), stats)
    fields = physical_fields(native, model.output_units, stats, model.options, raw=raw)
    if hasattr(model, "volume_axes") and not volume:
        # A cut of log(T) is not log of the cut. Supervise the physical trace only.
        fields = {k: interpolate_nodes(v, model.surface_stencil) for k, v in fields.items()}
        native = torch.stack(list(fields.values()), dim=1)
    return native, fields


def predict_fields(model, args, stats, *, raw=None, volume=False):
    """Decode only physical quantities, including direct and reduced coefficient fits."""
    if model.input_form == "fixed":
        return model.fields(*args, stats)
    _, fields = network_fields(model, args, stats, raw=raw, volume=volume)
    return fields
