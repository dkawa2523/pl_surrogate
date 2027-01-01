"""Field predictors and the data each architecture requires."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from . import evolution, grid_networks
from .blocks import frame_block, independent_frames, recompute, working_rows
from .cell import CellCNN, prepare_cell, validate_cell
from .cno import CNO
from .data import check_keys, check_scales, map_channels, require_names, vector
from .grid import brackets, interpolate_nodes, interpolation_nodes, map_shape, point_weights, section_grid, tensor_weights
from .model_inputs import check_constant, condition_names, frame_columns, scalar_inputs, scalar_names
from .point_inputs import fit_points, point_groups
from .pod import build_branch, field_basis, prepare_pod, validate_pod
from .projection import map_modes, projection_block, variance_modes
from .rbf import RBF, prepare_rbf, validate_rbf
from .transforms import (fit_fields, fit_reference, input_measure, physical_fields,
                         standardize, statistics, validate_residual, validate_transforms)
from .units import valid_unit

_WIDTH, _SLICES = 24, 32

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

_SPATIAL = {"gino", "rigno", "part_integral"}
_POINT_SETS = _SPATIAL | {"gnot"}
_SUPERVISED_BASES = ("response", "interaction")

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
    if kind in evolution.STEPS:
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


def check_initialization(options, method, saved, data, spec, signature, *, preserve_mapping=False):
    """Require the same field operator. A fitted basis would change the meaning of its weights."""
    if method != "field" or _family(options) == "pod" or "input_rank" in options:
        raise ValueError("initialize_from needs field training without a fitted input or POD basis")
    prior = restoration_options(saved, method)
    if options["kind"] != prior["kind"]:
        raise ValueError("initialize_from: incompatible model settings ['kind']")
    if options["kind"] == "transport_reaction":
        # Learned rates depend on the spatial and temporal discretization used to fit them.
        from .transport import inherit_integration
        inherit_integration(options, prior)
    current = restoration_options(options, method)
    if current["kind"] in evolution.STEPS:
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
    sample = data["train"][0][0]
    if _family(options) == "fourier" or options["kind"] == "gino":
        for values in (current, prior):
            spatial = values.setdefault("latent_grid", list(sample.shape[1:]))
            values["modes"] = grid_networks.mode_counts(values, len(spatial))
    # Compare the actual encoder layout. A scalar condition is constant by
    # construction, but requiring a spatial map to be constant is a real constraint.
    if "compact" in current or "compact" in prior:
        form = input_form(options, method)
        for values in (current, prior):
            columns = scalar_inputs(values, form, signature, len(sample.axes), sample.map_axes)
            required = set(condition_names(values, form)) - scalar_names(signature)
            values["compact"] = columns, required
    defaults = dict(width=_WIDTH, precision="float64", log_features=[], log_targets=[], asinh_targets=[],
                    slices=_SLICES, positive=[], inventory=[], boundaries={}, **grid_networks.FOURIER_DEFAULTS)
    if options["kind"] == "rigno" and ("regions" in current) != ("regions" in prior):
        from .graph import default_regions
        defaults["regions"] = default_regions(current, spec, sample.map_axes)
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
            or options.get("input_basis") in _SUPERVISED_BASES)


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
        maps = names - scalar_names(signature)
        if not maps:
            raise ValueError("cnn_deeponet requires at least one spatial map")
        if external and not any(
            "grid" in group and maps.issubset(map_channels(group, spec.get("drives", {})))
            for group in spec["map_grids"].values()
        ):
            raise ValueError("cnn_deeponet requires all spatial features on one input grid, not point lists")
    return variable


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
        slices = options.get("slices", _SLICES)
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
        ndim = validate_graph(options, spec, layouts, scalar_names(signature), signature.get("point_dimensions", {}))
    if family == "fourier" or kind == "gino":
        grid_networks.mode_counts(options, ndim)
    transformed = validate_transforms(options, spec["targets"], validation)
    if kind in evolution.STEPS:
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
        grid_networks.validate_fourier(options, spec["grid"], ndim, options.get("width", _WIDTH))
    elif family == "pod":
        validate_pod(options, spec)
    if type(options.get("compact", False)) is not bool:
        raise ValueError("compact must be boolean")
    bases = ("variance", *_SUPERVISED_BASES)
    if "input_basis" in options and (
        "input_rank" not in options or options["input_basis"] not in bases
    ):
        raise ValueError(f"input_basis requires input_rank and must be one of {bases}")
    if options.get("compact") and "input_rank" in options:
        raise ValueError("compact input cannot project maps")
    if family == "conditioned" or isinstance(options.get("center_field"), list):
        names = condition_names(options, "grid")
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


def check_query(options, sample, signature):
    dtype = torch.float32 if options.get("precision") == "float32" else torch.float64
    for key in options.get("point_frames", {}):
        w = point_weights(sample.map_axes[key])
        if ((w / w.sum()).to(dtype) == 0).any():
            raise ValueError(f"{key}: point weight vanishes at the model precision")
    if options["kind"] in evolution.STEPS:
        evolution.check_history(options, sample)
    if sample.query_grid is None:
        return
    if options["kind"] == "unet" and "input_rank" not in options:
        return
    # A fixed encoder grid is fine if it is independent of the requested grid.
    if _family(options) == "points" and "volume_grid" not in options:
        scalars = scalar_inputs(options, "points", signature, len(sample.axes), sample.map_axes)
        if scalars is not None and set(options["features"]) <= set(scalars) | sample.map_axes.keys():
            return
    raise ValueError(f"{sample.id}: use unprojected unet or grid-independent coordinate inputs for a case grid")


def prepare_options(options, data, spec, *, layouts, validation):
    """Resolve how to fit a candidate independently of its input layout."""
    sample = data["train"][0][0]
    features = options["features"]
    groups = validate(options, spec, layouts, sample.signature, validation=validation)
    family = _family(options)
    method = "field"
    basis = options.get("input_basis")
    if basis in _SUPERVISED_BASES:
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
        scalar = scalar_names(sample.signature)
        names = [k for k in features if k not in scalar]
        if form == "grid":
            names = [k for k in names if any(
                not torch.equal(s.raw[k], sample.raw[k][:1].expand_as(s.raw[k])) for s, _ in data["train"]
            )]
        if not names:
            raise ValueError("input_rank requires a varying input map")
        options["projected"] = names
    elif form == "dense":
        scalar = scalar_names(sample.signature)
        options["scalar_inputs"] = [k for k in features if k in scalar]
    if options.get("center_field"):
        for key in spec["targets"]:
            if not any(key in y and torch.isfinite(y[key]).any() for _, y in data["train"]):
                raise ValueError(f"{key}: center_field needs grid observations")
    if form == "history" and (
        not sample.signature["timed"] or not any(len(s.t) > 1 for s, _ in data["train"])
    ):
        raise ValueError(f"{options['kind']} requires at least one multi-frame training trajectory")
    if options["kind"] in evolution.STEPS:
        if options["kind"] in evolution.CELL_STEPS and any(len(s.t) < 2 for s, _ in data["train"]):
            raise ValueError(f"{options['kind']} needs an interval in each training trajectory")
        evolution.fit_clock(options, data["train"])
    if groups:
        fit_points(options, data["train"], groups)
        if options["kind"] in _SPATIAL:
            from .graph import fit_graph
            fit_graph(options, spec, data["train"])
    constant = condition_names(options, form)
    for pairs in data.values():
        for s, _ in pairs:
            check_constant(s, constant)
            check_query(options, s, sample.signature)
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


def _point_fields(decode, code, points):
    """Encode each frame once. Only independent queries can be split this way."""
    queries = points.flatten(1, -2)
    block = working_rows(code, len(code) * code.size(-1))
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


class BranchFusion(nn.Module):
    """Independent feature codes and their summed pair products, in one pass."""

    def __init__(self, sizes, width):
        super().__init__()
        self.sizes = sizes
        self.branches = nn.ModuleList(nn.Linear(n, width) for n in sizes)
        self.size = width * (len(sizes) + 1)

    def forward(self, z):
        codes = []
        total = pairs = z.new_zeros(())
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


def _map_size(axes, spatial):
    if axes and isinstance(axes.get("points"), str):
        return 0  # Case-specific columns travel with their positions, outside the fixed vector.
    return math.prod(map_shape(axes) if axes is not None else spatial)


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
                        target[i:i + step] = grid_networks.resize(
                            v[:, None], options["latent_grid"], antialias=True
                        ).flatten(1)[:, region]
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


def _build_grid(options, shape, spec, stats, *, fitting):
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
        return Transolver(channels, k, width, options.get("slices", _SLICES))
    if kind == "unet":
        return grid_networks.UNet(channels, k, width, ndim)
    if kind == "cno":
        return CNO(channels, k, width, spatial, "x_edges" in spec["grid"])
    if kind == "cell_cnn":
        return CellCNN(channels, k, width, options, spec, stats)
    if kind == "film_unet":
        controls = [options["features"].index(name) for name in options["condition"]]
        return grid_networks.FiLMUNet(channels, k, width, controls, ndim)
    if kind == "periodic_step":
        return evolution.PeriodicStep(options["features"], options["initial_features"], k, width,
                                      spatial, grid_networks.CONV[ndim - 1])
    if kind == "transport_reaction":
        from .transport import TransportReaction
        return TransportReaction(options, spec, width, stats, fitting=fitting)
    if kind == "diffusion_reaction":
        return evolution.DiffusionReaction(options, spec["grid"], width, stats)
    if kind == "gru":
        return grid_networks.GridGRU(channels, k, width, ndim)
    if kind == "conv_rnn":
        return grid_networks.ConvRNN(channels, k, width, ndim)
    if _family(options) == "fourier":
        return grid_networks.build_fourier(options, channels, k, width, spatial, spec)
    raise ValueError(f"missing predictor construction for {kind!r}")


def _build_encoder(options, shape, spec, signature, layouts, columns, training, stats):
    """Size each input on its own support before choosing a field or independent point decoder."""
    c, k, *spatial = shape
    width = options.get("width", _WIDTH)
    kind = options["kind"]
    names = options["features"]
    scalars, maps = columns.scalars, columns.maps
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
            size, modes = grid_networks.fourier_grid(options, spatial)
            fourier = size, nn.Sequential(*(grid_networks.FourierLayer(width, modes, size) for _ in range(2)))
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
        encoder = grid_networks.ConvEncoder(c - len(maps), len(maps), source, width)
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
    columns = frame_columns(options, form, signature, shape, layouts, groups)
    projection = None
    if "projected" in options:
        size = options.get("latent_grid", shape[2:])
        pixels = sum(_map_size(layouts.get(key), size) for key in options["projected"])
        projection = _map_projection(options, spec, training, stats, columns.maps, pixels)
    center = options.get("center_field")
    reference = fit_reference(options, spec, shape[1:], training, stats) if center else {}

    # Plain per-predictor metadata is rebuilt identically at fit and restore.
    # Only applicable layouts contribute attributes. Learned tensors remain buffers.
    layout: dict[str, object] = dict(frame_columns=columns, output_units=spec["targets"], input_form=form)
    if family == "rbf":
        model = RBF(options, shape, spec, layouts)
    elif form == "fixed":
        model = build_branch(options, shape, spec, training, stats)
    elif form in {"grid", "history"}:
        model = _build_grid(options, shape, spec, stats, fitting=training is not None)
    else:
        model = _build_encoder(options, shape, spec, signature, layouts, columns, training, stats)

    if projection is not None:
        for key, value in zip(("map_mean", "projection", "coupling"), projection, strict=True):
            model.register_buffer(key, value)
    if "volume_grid" in options:
        axes, pairs = _volume_output(options, spec)
        nodes, stencil = interpolation_nodes(axes, pairs)
        layout.update(volume_axes=axes, volume_nodes=nodes, surface_stencil=stencil)
    if not hasattr(model, "options"):
        layout["options"] = options
    if isinstance(center, list):
        layout["trend_columns"] = [options["features"].index(key) for key in center]
    for name, value in layout.items():
        setattr(model, name, value)
    model = model.float() if options.get("precision") == "float32" else model.double()
    # Register the double precision reference after casting the network.
    for key, value in reference.items():
        model.register_buffer(key, value)
    return model


def prediction_block(model, sample):
    """Bound dense grids and point queries before stacking their input channels."""
    if model.input_form == "history":
        shape = sample.shape[1:]
        hidden = frame_block(next(model.parameters()), model.options.get("width", _WIDTH), shape)
        # Physical inputs and decoded fields may be wider or more precise than the state.
        channels = len(model.frame_columns.order) + len(shape)
        decoded = working_rows(sample.t, len(model.output_units) * math.prod(shape))
        limit = min(hidden, working_rows(sample.t, channels * math.prod(shape)), decoded)
        n = len(sample.t)
        # Reuse training-sized workspaces for small results. For a result that
        # itself spans blocks, fill the budget to avoid many tiny transfers.
        return min(limit, math.isqrt(n)) if limit < n <= decoded else limit
    if model.input_form not in {"grid", "points"}:
        return len(sample.t)
    width = max(model.options.get("width", _WIDTH), len(sample.names) + 1 + len(sample.axes))
    if model.input_form == "points":
        sites = len(model.volume_nodes) if hasattr(model, "volume_nodes") else math.prod(sample.shape[1:])
        return working_rows(sample.t, sites * width)
    return frame_block(sample.t, width, sample.shape[1:])


def forward_frames(model, args, *, carry=None):
    if model.input_form == "grid":
        frames, = args
        shape = getattr(model, "fourier_shape", None)

        def evaluate(x):
            return grid_networks.fourier_output(model, x) if shape else model(x)

        z = independent_frames(evaluate, frames, model.options.get("width", _WIDTH), shape or frames.shape[2:])
    else:
        z = model(*args) if carry is None else model(*args, carry=carry)
    if hasattr(model, "trend"):
        amplitude = args[0].flatten(2)[:, model.trend_columns, 0].to(model.trend) @ model.trend.T
        z = (z + amplitude.reshape(*amplitude.shape, *(1,) * (z.ndim - 2))) * model.response
    return z + model.reference if hasattr(model, "reference") else z


def network_fields(model, args, stats, *, raw=None, volume=False, carry=None):
    native = fit_fields(forward_frames(model, args, carry=carry).to(stats["scale"]), stats)
    fields = physical_fields(native, model.output_units, stats, model.options, raw=raw)
    if hasattr(model, "volume_axes") and not volume:
        # A cut of log(T) is not log of the cut. Supervise the physical trace only.
        fields = {k: interpolate_nodes(v, model.surface_stencil) for k, v in fields.items()}
        native = torch.stack(list(fields.values()), dim=1)
    return native, fields


def predict_fields(model, args, stats, *, raw=None, volume=False, carry=None):
    """Decode only physical quantities, including direct and reduced coefficient fits."""
    if model.input_form == "fixed":
        return model.fields(*args, stats)
    _, fields = network_fields(model, args, stats, raw=raw, volume=volume, carry=carry)
    return fields
