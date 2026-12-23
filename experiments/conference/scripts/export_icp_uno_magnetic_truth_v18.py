#!/usr/bin/env python
"""Export magnetic-field grids from already-solved UNO validation MPH files.

This script does not run a COMSOL study.  It only loads the saved solved MPH
artifacts for the anchor and middle-coil shift cases and re-runs the existing
``data9`` export node (Magnetic flux density) into an isolated v18 directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
THREE_ROOT = ROOT / "artifacts/comsol_validation/uno_three_geometry_v1/models"
LEFT_ROOT = ROOT / "artifacts/comsol_validation/uno_unequal_spacing_left_v2/models"
DEFAULT_OUT = ROOT / "artifacts/comsol_validation/uno_sdf_magnetic_v18"
MODEL_PATHS = {
    "left_shift": LEFT_ROOT / "unequal_spacing_left.mph",
    "anchor": THREE_ROOT / "anchor.mph",
    "right_shift": THREE_ROOT / "unequal_spacing.mph",
}
EXPORT_NODE = "data9"


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--cores", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_header(path: Path) -> dict[str, Any]:
    header: list[str] = []
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        for line in handle:
            if not line.startswith("%"):
                break
            header.append(line.strip())
    joined = "\n".join(header)
    required = ("mf.Br (T)", "mf.Bphi (T)", "mf.Bz (T)")
    missing = [name for name in required if name not in joined]
    if missing:
        raise ValueError(f"export is not the expected magnetic-field table: missing={missing}")
    nodes = None
    for line in header:
        if line.startswith("% Nodes,"):
            nodes = int(line.split(",", 1)[1])
            break
    if nodes != 264000:
        raise ValueError(f"unexpected magnetic export node count: {nodes}")
    return {"nodes": nodes, "header": header}


def _stop_owned_server(client: Any) -> None:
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


def main() -> None:
    args = _args()
    out_dir = args.out_dir.resolve()
    fields_dir = out_dir / "fields"
    fields_dir.mkdir(parents=True, exist_ok=True)
    for path in MODEL_PATHS.values():
        if not path.is_file():
            raise FileNotFoundError(path)

    import mph

    manifest: dict[str, Any] = {
        "schema": "icp_uno_magnetic_truth_export_v18",
        "created_local": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "comsol_action": "export_only_from_saved_solved_models",
        "study_run_count": 0,
        "new_training_case_count": 0,
        "export_node": EXPORT_NODE,
        "cases": [],
    }
    client = mph.start(cores=int(args.cores))
    try:
        for index, (name, model_path) in enumerate(MODEL_PATHS.items(), start=1):
            destination = fields_dir / f"{name}__magnetic_field.csv"
            print(f"[{index}/{len(MODEL_PATHS)}] export {name}", flush=True)
            if destination.is_file() and destination.stat().st_size > 1000 and not args.overwrite:
                header = _validate_header(destination)
                manifest["cases"].append(
                    {
                        "name": name,
                        "status": "skipped_complete",
                        "source_model": model_path.resolve().as_posix(),
                        "source_model_sha256": _sha256(model_path),
                        "output": destination.relative_to(out_dir).as_posix(),
                        **header,
                    }
                )
                continue
            model = client.load(str(model_path.resolve()))
            try:
                export = model.java.result().export(EXPORT_NODE)
                export.set("filename", str(destination))
                export.run()
                if not destination.is_file() or destination.stat().st_size < 1000:
                    raise RuntimeError(f"COMSOL magnetic export missing or too small: {destination}")
                header = _validate_header(destination)
                manifest["cases"].append(
                    {
                        "name": name,
                        "status": "success",
                        "source_model": model_path.resolve().as_posix(),
                        "source_model_sha256": _sha256(model_path),
                        "output": destination.relative_to(out_dir).as_posix(),
                        **header,
                    }
                )
            finally:
                try:
                    client.remove(model)
                except Exception:
                    client.clear()
    except Exception as exc:
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        manifest["traceback"] = traceback.format_exc()
        raise
    finally:
        _stop_owned_server(client)
        manifest["completed_local"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
        manifest["complete"] = len(manifest["cases"]) == len(MODEL_PATHS) and all(
            row.get("status") in {"success", "skipped_complete"}
            for row in manifest["cases"]
        )
        (out_dir / "run_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    print(out_dir / "run_manifest.json", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    main()
