#!/usr/bin/env python
"""Run COMSOL truth cases for the three hidden-geometry UNO examples.

This script is deliberately independent from ``src/`` and from the original
COMSOL dataset project.  It loads a fresh copy of the verified
``icp_coil_optimization.mph`` model for each case, fixes the seven operating
and common-geometry parameters to the training anchor ``case_g023_op03``, and
inserts one geometry operation immediately after the coil array:

* unequal spacing: move only ``arr1(2,1)`` radially by +2.5 cm;
* individual size: scale only ``arr1(2,1)`` by 1.6 about its centre;
* individual height: move only ``arr1(2,1)`` axially by +1.5 cm.

The existing propagated selection ``geom1_r7_dom`` is retained, so the
Magnetic Fields ``Domain Coil`` feature continues to receive all three coil
domains.  Four core fields, final geometry, and a solved MPH copy are exported
for direct comparison with the saved Dimension/SDF UNO checkpoints.

Run with the Python environment that contains ``mph`` and ``jpype1``::

    C:\\Users\\user\\Desktop\\COMSOL\\python_code_ICP\\comsol_dataset\\.venv-win\\Scripts\\python.exe \
        experiments\\conference\\scripts\\run_icp_uno_three_geometry_comsol_v1.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL = Path(
    r"C:\Users\user\Desktop\COMSOL\python_code_ICP\comsol_dataset\icp_coil_optimization.mph"
)
DEFAULT_OUT = ROOT / "artifacts/comsol_validation/uno_three_geometry_v1"

ANCHOR_PARAMETERS: dict[str, float | int] = {
    "llcoil": 0.9982,
    "rrc": 7.949,
    "nncoil": 3,
    "rrce": 20.9332,
    "zzc": 3.2936,
    "pp": 1467.423,
    "pp0": 0.05646,
}

EXPORTS: dict[str, tuple[str, str]] = {
    "ne": ("data2", "electron_density"),
    "ni": ("data3", "ion_density"),
    "Te": ("data4", "electron_temperature"),
    "phi": ("data5", "electric_potential"),
}


@dataclass(frozen=True)
class Variant:
    name: str
    label: str
    operation: str | None
    settings: dict[str, Any]


VARIANTS = (
    Variant("anchor", "Training anchor", None, {}),
    Variant(
        "unequal_spacing",
        "Middle coil radial shift +2.5 cm",
        "Move",
        {"displ": ["2.5[cm]", "0[cm]"]},
    ),
    Variant(
        "individual_size",
        "Middle coil side length x1.6",
        "Scale",
        {
            "factor": ["1.6", "1.6"],
            "pos": [
                "rc+(rce-rc)/nCoil+Lcoil/2",
                "Zcoil+Lcoil/2",
            ],
        },
    ),
    Variant(
        "individual_height",
        "Middle coil axial shift +1.5 cm",
        "Move",
        {"displ": ["0[cm]", "1.5[cm]"]},
    ),
)


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--cores", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=[item.name for item in VARIANTS],
        default=[item.name for item in VARIANTS],
    )
    parser.add_argument(
        "--no-save-models",
        action="store_true",
        help="Do not save solved MPH copies (field CSV and geometry are still saved).",
    )
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _variant_outputs(out_dir: Path, name: str, save_model: bool) -> list[Path]:
    paths = [
        out_dir / "geometry" / f"{name}.mphtxt",
        *[out_dir / "fields" / f"{name}__{stem}.csv" for _, stem in EXPORTS.values()],
    ]
    if save_model:
        paths.append(out_dir / "models" / f"{name}.mph")
    return paths


def _configure_variant(model: Any, variant: Variant) -> dict[str, Any]:
    geom = model.java.component("comp1").geom("geom1")
    before = [str(value) for value in geom.feature().tags()]
    if before.index("fin") != 9 or before.index("arr1") != 8:
        raise RuntimeError(f"unexpected verified geometry order: {before}")

    if variant.operation is not None:
        feature = geom.feature().create("uno_mid", variant.operation)
        feature.label(f"UNO validation: {variant.label}")
        feature.selection("input").set(["arr1(2,1)"])
        for key, value in variant.settings.items():
            feature.set(key, value)
        feature.set("selresult", "off")
        # Insert after Array 1 and before Form Union.  This consumes and
        # replaces only the second array object while propagated r7 selections
        # continue to contain all coil domains.
        geom.feature().move("uno_mid", 9)

    geom.run()
    after = [str(value) for value in geom.feature().tags()]
    coil_domains = [int(value) for value in model.java.selection("geom1_r7_dom").entities()]
    physics_domains = [
        int(value)
        for value in model.java.component("comp1")
        .physics("mf")
        .feature("coil1")
        .selection()
        .entities()
    ]
    if len(coil_domains) != 3 or sorted(coil_domains) != sorted(physics_domains):
        raise RuntimeError(
            "coil selection propagation failed: "
            f"geometry={coil_domains}, magnetic_fields={physics_domains}"
        )
    return {
        "feature_order_before": before,
        "feature_order_after": after,
        "coil_domain_entities": coil_domains,
        "magnetic_fields_coil_entities": physics_domains,
    }


def _run_export(model: Any, node: str, path: Path) -> None:
    feature = model.java.result().export(node)
    feature.set("filename", str(path))
    feature.run()
    if not path.exists() or path.stat().st_size < 1000:
        raise RuntimeError(f"COMSOL export missing or too small: {path}")


def _run_one(
    client: Any,
    model_path: Path,
    out_dir: Path,
    variant: Variant,
    *,
    overwrite: bool,
    save_model: bool,
) -> dict[str, Any]:
    outputs = _variant_outputs(out_dir, variant.name, save_model)
    if not overwrite and all(path.exists() and path.stat().st_size > 1000 for path in outputs):
        return {
            "name": variant.name,
            "label": variant.label,
            "status": "skipped_complete",
            "elapsed_s": 0.0,
            "outputs": {path.name: str(path.relative_to(out_dir)) for path in outputs},
        }

    start = time.perf_counter()
    model = client.load(str(model_path))
    try:
        for name, value in ANCHOR_PARAMETERS.items():
            model.parameter(name, str(value))

        selection_qa = _configure_variant(model, variant)
        geometry_path = out_dir / "geometry" / f"{variant.name}.mphtxt"
        model.java.component("comp1").geom("geom1").exportFinal(str(geometry_path))

        solve_start = time.perf_counter()
        model.java.study("std2").run()
        solve_elapsed = time.perf_counter() - solve_start

        exported: dict[str, str] = {"geometry": str(geometry_path.relative_to(out_dir))}
        for field, (node, stem) in EXPORTS.items():
            path = out_dir / "fields" / f"{variant.name}__{stem}.csv"
            _run_export(model, node, path)
            exported[field] = str(path.relative_to(out_dir))

        if save_model:
            saved_model = out_dir / "models" / f"{variant.name}.mph"
            model.save(str(saved_model))
            exported["model"] = str(saved_model.relative_to(out_dir))

        return {
            "name": variant.name,
            "label": variant.label,
            "status": "success",
            "elapsed_s": time.perf_counter() - start,
            "solve_elapsed_s": solve_elapsed,
            "operation": variant.operation,
            "settings": variant.settings,
            "selection_qa": selection_qa,
            "outputs": exported,
        }
    finally:
        try:
            client.remove(model)
        except Exception:
            client.clear()


def main() -> None:
    args = _args()
    model_path = args.model.resolve()
    out_dir = args.out_dir.resolve()
    if not model_path.exists():
        raise FileNotFoundError(model_path)
    for directory in (out_dir, out_dir / "fields", out_dir / "geometry", out_dir / "models"):
        directory.mkdir(parents=True, exist_ok=True)

    chosen = {str(value) for value in args.variants}
    variants = [item for item in VARIANTS if item.name in chosen]
    manifest: dict[str, Any] = {
        "schema": "icp_uno_three_geometry_comsol_validation_v1",
        "created_local": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "host": platform.node(),
        "platform": platform.platform(),
        "model_path": str(model_path),
        "model_sha256": _sha256(model_path),
        "study": {"tag": "std2", "name": "Study 2: Optimization"},
        "parameters": ANCHOR_PARAMETERS,
        "variants": [asdict(item) for item in variants],
        "runs": [],
    }

    import mph  # Imported late so --help works without the COMSOL environment.

    client = mph.start(cores=int(args.cores))
    try:
        try:
            probe = client.load(str(model_path))
            manifest["comsol_version"] = str(probe.version())
            client.remove(probe)
        except Exception:
            manifest["comsol_version"] = ""

        for index, variant in enumerate(variants, start=1):
            print(f"[{index}/{len(variants)}] {variant.name}: {variant.label}", flush=True)
            try:
                result = _run_one(
                    client,
                    model_path,
                    out_dir,
                    variant,
                    overwrite=bool(args.overwrite),
                    save_model=not bool(args.no_save_models),
                )
            except Exception as exc:
                result = {
                    "name": variant.name,
                    "label": variant.label,
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }
                manifest["runs"].append(result)
                (out_dir / "run_manifest.json").write_text(
                    json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                raise
            manifest["runs"].append(result)
            print(
                f"  status={result['status']} elapsed={result.get('elapsed_s', 0.0):.1f}s",
                flush=True,
            )
            (out_dir / "run_manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
            )
    finally:
        try:
            client.clear()
        except Exception:
            pass
        # MPh 1.3 may leave its client-server backend alive until interpreter
        # shutdown.  Ask the owned local server to stop explicitly when one
        # exists; this does not affect independently launched COMSOL sessions.
        try:
            import mph.session

            if getattr(client, "port", None):
                client.disconnect()
            server = getattr(mph.session, "server", None)
            if server is not None and server.running():
                server.stop()
        except Exception:
            pass

    failed = [row for row in manifest["runs"] if row["status"] == "failed"]
    manifest["complete"] = not failed and len(manifest["runs"]) == len(variants)
    manifest["completed_local"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
    (out_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"manifest={out_dir / 'run_manifest.json'}", flush=True)


if __name__ == "__main__":
    # Prevent editable imports in the external COMSOL environment from writing
    # bytecode into the user's source directories.
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    main()
