"""Benchmark manifest writer."""

from __future__ import annotations

import hashlib
import platform
import sys
from pathlib import Path
from typing import Any

from plasma_surrogate.core.artifact_store import ArtifactStore
from plasma_surrogate.core.contracts import build_product_manifest


def collect_source_provenance() -> dict[str, str]:
    """Identify the package executing this fit, including wheel or snapshot installs."""
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for source in sorted(root.rglob("*.py")):
        digest.update(source.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(source.read_bytes()).digest())
    return {
        "package_sha256": digest.hexdigest(),
        "package_root": str(root),
        "python_executable": str(Path(sys.executable).resolve()),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }


def save_manifest(
    store: ArtifactStore, *, split: dict[str, Any], resolved: dict[str, Any], provenance: dict[str, Any],
) -> None:
    manifest = build_product_manifest(split=split, resolved=resolved)
    manifest["artifacts"]["source_provenance"] = provenance
    store.save_json("manifest.json", manifest)


__all__ = ["save_manifest", "collect_source_provenance"]
