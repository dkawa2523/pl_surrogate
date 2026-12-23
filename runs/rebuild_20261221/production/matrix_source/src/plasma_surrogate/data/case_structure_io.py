"""Read the fixed-grid arrays stored in a case structure NPZ."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import BinaryIO
from zipfile import BadZipFile

import numpy as np


_BINARY_KEYS = ("mask_plasma", "mask_coil", "part_mask_stack")


def read_case_structure_npz(
    source: str | Path | BinaryIO,
    *,
    shape: tuple[int, int],
    case_id: str | None = None,
    path_label: str | Path | None = None,
    require_mask_coil: bool = False,
    require_mask_plasma: bool = True,
    required_grid_fields: Sequence[str] = (),
    optional_grid_fields: Sequence[str] = (),
) -> dict[str, np.ndarray]:
    """Validate the declared arrays without deriving model features."""
    if isinstance(source, (str, Path)):
        source = Path(source)
        label = path_label or source
    else:
        label = path_label or getattr(source, "name", "<stream>")
    context = f"structure npz for case={case_id!r}: {label}" if case_id is not None else f"structure npz: {label}"
    if isinstance(source, Path) and not source.is_file():
        raise FileNotFoundError(f"structure npz not found: {context}")
    required_masks = tuple(name for name, required in (
        ("mask_plasma", require_mask_plasma), ("mask_coil", require_mask_coil)
    ) if required)
    try:
        archive = np.load(source, allow_pickle=False)
    except (OSError, ValueError, EOFError, BadZipFile) as exc:
        raise ValueError(f"cannot read structure npz: {context}") from exc
    if isinstance(archive, np.ndarray):
        raise ValueError(f"expected an NPZ archive: {context}")

    result: dict[str, np.ndarray] = {}
    with archive as data:
        for key in (*required_masks, *required_grid_fields):
            if key not in data.files:
                raise ValueError(f"structure npz missing key={key!r}: {context}")
        for key in dict.fromkeys((*_BINARY_KEYS, *optional_grid_fields, *required_grid_fields)):
            if key not in data.files:
                continue
            try:
                array = data[key]
                if array.dtype.kind not in "biuf":
                    raise ValueError(f"unsupported dtype={array.dtype}")
                array = array.astype(np.float32, copy=False)
            except (OSError, TypeError, ValueError, EOFError, BadZipFile) as exc:
                raise ValueError(f"structure npz requires a numeric array for key={key!r}: {context}") from exc
            if key == "part_mask_stack":
                valid_shape = array.ndim == 3 and array.shape[1:] == shape
                expected = f"[P,{shape[0]},{shape[1]}]"
            else:
                valid_shape = array.shape == shape
                expected = str(shape)
            if not valid_shape:
                raise ValueError(
                    f"structure npz shape mismatch for key={key}: expected={expected}, got={array.shape}: {context}"
                )
            if not np.all(np.isfinite(array)):
                raise ValueError(f"structure npz contains non-finite values for key={key}: {context}")
            result[key] = (array > 0.5).astype(np.float32) if key in _BINARY_KEYS else array
    return result
