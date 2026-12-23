#!/usr/bin/env python
"""Run the COMSOL truth case for a left-shifted middle ICP coil.

The middle object ``arr1(2,1)`` is moved -2.5 cm in the radial direction.
All seven common geometry and operating parameters remain fixed to the
``case_g023_op03`` anchor.  The implementation reuses the selection and export
checks from ``run_icp_uno_three_geometry_comsol_v1.py`` but writes to a new
validation directory, so no existing COMSOL result or training artifact is
modified.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
from pathlib import Path
import sys
import time
import traceback


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.conference.scripts import run_icp_uno_three_geometry_comsol_v1 as base


DEFAULT_OUT = base.ROOT / "artifacts/comsol_validation/uno_unequal_spacing_left_v2"
LEFT_VARIANT = base.Variant(
    "unequal_spacing_left",
    "Middle coil radial shift -2.5 cm",
    "Move",
    {"displ": ["-2.5[cm]", "0[cm]"]},
)


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=base.DEFAULT_MODEL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--cores", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-save-model", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _args()
    model_path = args.model.resolve()
    out_dir = args.out_dir.resolve()
    if not model_path.exists():
        raise FileNotFoundError(model_path)
    for directory in (out_dir, out_dir / "fields", out_dir / "geometry", out_dir / "models"):
        directory.mkdir(parents=True, exist_ok=True)

    manifest = {
        "schema": "icp_uno_unequal_spacing_left_comsol_validation_v2",
        "created_local": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "host": platform.node(),
        "platform": platform.platform(),
        "model_path": str(model_path),
        "model_sha256": base._sha256(model_path),
        "study": {"tag": "std2", "name": "Study 2: Optimization"},
        "parameters": base.ANCHOR_PARAMETERS,
        "variant": {
            "name": LEFT_VARIANT.name,
            "label": LEFT_VARIANT.label,
            "operation": LEFT_VARIANT.operation,
            "settings": LEFT_VARIANT.settings,
        },
        "runs": [],
    }

    import mph

    client = mph.start(cores=int(args.cores))
    try:
        try:
            probe = client.load(str(model_path))
            manifest["comsol_version"] = str(probe.version())
            client.remove(probe)
        except Exception:
            manifest["comsol_version"] = ""

        print(f"[1/1] {LEFT_VARIANT.name}: {LEFT_VARIANT.label}", flush=True)
        try:
            result = base._run_one(
                client,
                model_path,
                out_dir,
                LEFT_VARIANT,
                overwrite=bool(args.overwrite),
                save_model=not bool(args.no_save_model),
            )
        except Exception as exc:
            result = {
                "name": LEFT_VARIANT.name,
                "label": LEFT_VARIANT.label,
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

    manifest["complete"] = (
        len(manifest["runs"]) == 1
        and manifest["runs"][0].get("status") in {"success", "skipped_complete"}
    )
    manifest["completed_local"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
    manifest_path = out_dir / "run_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"manifest={manifest_path}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    main()
