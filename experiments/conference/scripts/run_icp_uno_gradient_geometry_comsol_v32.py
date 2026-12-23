#!/usr/bin/env python
"""Run conditional COMSOL truth cases for left-to-right coil gradients.

The script is independent from ``src/`` and does not modify the training
dataset.  It starts from the verified ``case_g023_op03`` operating point and
creates individual-coil geometry changes whose values remain within the v29
training marginal ranges.

The intended staged execution is:

1. run ``anchor`` and ``size_gradient``;
2. measure the COMSOL Bohm-profile response;
3. run a height-only or combined gradient when the size-only response is below
   the pre-declared 2% relative-L2 gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
from dataclasses import asdict, dataclass
from pathlib import Path
import time
import traceback
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL = Path(r"C:\Users\user\Desktop\COMSOL\python_code_ICP\comsol_dataset\icp_coil_optimization.mph")
DEFAULT_OUT = ROOT / "artifacts/comsol_validation/uno_gradient_geometry_v32"

ANCHOR_PARAMETERS: dict[str, float | int] = {
    "llcoil": 0.9982,
    "rrc": 7.949,
    "nncoil": 3,
    "rrce": 20.9332,
    "zzc": 3.2936,
    "pp": 1467.423,
    "pp0": 0.05646,
}
SIZE_CM = (0.60, 1.00, 1.40)
EQUAL_SIZE_CM = tuple(float(ANCHOR_PARAMETERS["llcoil"]) for _ in range(3))
MILD_HEIGHT_OFFSETS_CM = (-0.25, 0.0, 0.25)
HEIGHT_OFFSETS_CM = (-0.5, 0.0, 0.5)
TRAIN_RANGES = {
    "coil_side_length_cm": [0.5085, 1.4815],
    "common_height_parameter_cm": [0.0705, 4.9224],
    "common_height_parameter_central_50pct_cm": [1.1845, 3.8438],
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
    side_lengths_cm: tuple[float, float, float] | None
    axial_offsets_cm: tuple[float, float, float] | None


VARIANTS = (
    Variant("anchor", "Original equal-size/equal-height coils", None, None),
    Variant("size_gradient", "Left-to-right side lengths 0.60/1.00/1.40 cm", SIZE_CM, (0.0, 0.0, 0.0)),
    Variant(
        "height_gradient_mild",
        "Equal side lengths plus axial offsets -0.25/0/+0.25 cm",
        EQUAL_SIZE_CM,
        MILD_HEIGHT_OFFSETS_CM,
    ),
    Variant(
        "height_gradient",
        "Equal side lengths plus axial offsets -0.5/0/+0.5 cm",
        EQUAL_SIZE_CM,
        HEIGHT_OFFSETS_CM,
    ),
    Variant(
        "size_height_gradient",
        "Size gradient plus axial offsets -0.5/0/+0.5 cm",
        SIZE_CM,
        HEIGHT_OFFSETS_CM,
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
    parser.add_argument("--no-save-models", action="store_true")
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _variant_outputs(out_dir: Path, name: str, save_model: bool) -> list[Path]:
    outputs = [
        out_dir / "geometry" / f"{name}.mphtxt",
        *[out_dir / "fields" / f"{name}__{stem}.csv" for _, stem in EXPORTS.values()],
    ]
    if save_model:
        outputs.append(out_dir / "models" / f"{name}.mph")
    return outputs


def _configure_variant(model: Any, variant: Variant) -> dict[str, Any]:
    geom = model.java.component("comp1").geom("geom1")
    before = [str(value) for value in geom.feature().tags()]
    if before.index("arr1") != 8 or before.index("fin") != 9:
        raise RuntimeError(f"unexpected verified geometry order: {before}")

    created: list[dict[str, Any]] = []
    insert_at = 9
    if variant.side_lengths_cm is not None:
        base_size = float(ANCHOR_PARAMETERS["llcoil"])
        offsets = variant.axial_offsets_cm or (0.0, 0.0, 0.0)
        for coil_index, (target_size, axial_offset) in enumerate(
            zip(variant.side_lengths_cm, offsets, strict=True), start=1
        ):
            factor = float(target_size) / base_size
            scale_tag = f"uno_s{coil_index}"
            scale = geom.feature().create(scale_tag, "Scale")
            scale.label(f"UNO: coil {coil_index} side length {target_size:.2f} cm")
            scale.selection("input").set([f"arr1({coil_index},1)"])
            scale.set("factor", [f"{factor:.12g}", f"{factor:.12g}"])
            scale.set(
                "pos",
                [
                    f"rc+{coil_index - 1}*(rce-rc)/nCoil+Lcoil/2",
                    "Zcoil+Lcoil/2",
                ],
            )
            scale.set("selresult", "off")
            geom.feature().move(scale_tag, insert_at)
            insert_at += 1
            output_tag = scale_tag
            created.append(
                {
                    "tag": scale_tag,
                    "operation": "Scale",
                    "coil_index": coil_index,
                    "input": f"arr1({coil_index},1)",
                    "target_side_length_cm": float(target_size),
                    "factor": factor,
                }
            )
            if abs(float(axial_offset)) > 1.0e-12:
                move_tag = f"uno_z{coil_index}"
                move = geom.feature().create(move_tag, "Move")
                move.label(f"UNO: coil {coil_index} axial offset {axial_offset:+.2f} cm")
                move.selection("input").set([output_tag])
                move.set("displ", ["0[cm]", f"{float(axial_offset):.12g}[cm]"])
                move.set("selresult", "off")
                geom.feature().move(move_tag, insert_at)
                insert_at += 1
                created.append(
                    {
                        "tag": move_tag,
                        "operation": "Move",
                        "coil_index": coil_index,
                        "input": output_tag,
                        "axial_offset_cm": float(axial_offset),
                    }
                )

    geom.run()
    after = [str(value) for value in geom.feature().tags()]
    coil_domains = [int(value) for value in model.java.selection("geom1_r7_dom").entities()]
    physics_domains = [
        int(value)
        for value in model.java.component("comp1").physics("mf").feature("coil1").selection().entities()
    ]
    if len(coil_domains) != 3 or sorted(coil_domains) != sorted(physics_domains):
        raise RuntimeError(
            "coil selection propagation failed: "
            f"geometry={coil_domains}, magnetic_fields={physics_domains}"
        )
    return {
        "feature_order_before": before,
        "feature_order_after": after,
        "created_operations": created,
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
            "side_lengths_cm": variant.side_lengths_cm,
            "axial_offsets_cm": variant.axial_offsets_cm,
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
    manifest_path = out_dir / "run_manifest.json"
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    for directory in (out_dir, out_dir / "fields", out_dir / "geometry", out_dir / "models"):
        directory.mkdir(parents=True, exist_ok=True)

    model_sha = _sha256(model_path)
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("model_sha256") != model_sha:
            raise RuntimeError("existing manifest uses a different source COMSOL model")
    else:
        manifest = {
            "schema": "icp_uno_gradient_geometry_comsol_v32",
            "created_local": time.strftime("%Y-%m-%d %H:%M:%S %z"),
            "host": platform.node(),
            "platform": platform.platform(),
            "model_path": str(model_path),
            "model_sha256": model_sha,
            "study": {"tag": "std2", "name": "Study 2: Optimization"},
            "parameters": ANCHOR_PARAMETERS,
            "training_ranges": TRAIN_RANGES,
            "variants": [asdict(item) for item in VARIANTS],
            "runs": [],
        }

    # Refresh declared case metadata when a variant definition is revised and
    # re-run with --overwrite; completed run rows are replaced below.
    manifest["parameters"] = ANCHOR_PARAMETERS
    manifest["training_ranges"] = TRAIN_RANGES
    manifest["variants"] = [asdict(item) for item in VARIANTS]

    chosen_names = {str(value) for value in args.variants}
    chosen = [item for item in VARIANTS if item.name in chosen_names]
    existing = {str(row["name"]): row for row in manifest.get("runs", [])}

    import mph  # Imported late so --help and compilation work without COMSOL.

    client = mph.start(cores=int(args.cores))
    try:
        if not manifest.get("comsol_version"):
            probe = client.load(str(model_path))
            try:
                manifest["comsol_version"] = str(probe.version())
            finally:
                client.remove(probe)
        for index, variant in enumerate(chosen, start=1):
            outputs = _variant_outputs(out_dir, variant.name, not bool(args.no_save_models))
            if (
                not bool(args.overwrite)
                and variant.name in existing
                and existing[variant.name].get("status") in {"success", "skipped_complete"}
                and all(path.exists() and path.stat().st_size > 1000 for path in outputs)
            ):
                print(f"[{index}/{len(chosen)}] {variant.name}: existing complete result", flush=True)
                continue
            print(f"[{index}/{len(chosen)}] {variant.name}: {variant.label}", flush=True)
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
                existing[variant.name] = result
                manifest["runs"] = [existing[name] for name in [item.name for item in VARIANTS] if name in existing]
                manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
                raise
            existing[variant.name] = result
            print(f"  status={result['status']} elapsed={result.get('elapsed_s', 0.0):.1f}s", flush=True)
            manifest["runs"] = [existing[name] for name in [item.name for item in VARIANTS] if name in existing]
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    finally:
        try:
            client.clear()
        except Exception:
            pass
        try:
            import mph.session

            if getattr(client, "port", None):
                client.disconnect()
            server = getattr(mph.session, "server", None)
            if server is not None and server.running():
                server.stop()
        except Exception:
            pass

    manifest["runs"] = [existing[name] for name in [item.name for item in VARIANTS] if name in existing]
    successful = {
        row["name"] for row in manifest["runs"] if row.get("status") in {"success", "skipped_complete"}
    }
    manifest["completed_variants"] = sorted(successful)
    manifest["complete"] = successful == {item.name for item in VARIANTS}
    manifest["updated_local"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"manifest={manifest_path}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    main()
