from __future__ import annotations

import json

from plasma_surrogate.benchmark.manifest import collect_source_provenance, save_manifest
from plasma_surrogate.core.artifact_store import ArtifactStore


def test_benchmark_manifest_writer_uses_nested_manifest_without_flat_resolved(tmp_path):
    save_manifest(
        ArtifactStore(tmp_path),
        split={"train": ["a"]},
        resolved={
            "input_mode_effective": "table_only",
            "loss_protocol_effective": "plasma_surrogate_v3",
            "artifact_hashes": {"lock_hash": "abc"},
        },
        provenance=collect_source_provenance(),
    )

    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))

    assert manifest["input_mode"]["input_mode_effective"] == "table_only"
    assert manifest["training"]["loss_protocol_effective"] == "plasma_surrogate_v3"
    assert manifest["artifacts"]["split"] == {"train": ["a"]}
    assert manifest["artifacts"]["artifact_hashes"]["lock_hash"] == "abc"
    provenance = manifest["artifacts"]["source_provenance"]
    assert len(provenance["package_sha256"]) == 64
    assert provenance["python_version"] and provenance["python_executable"]
    assert "resolved" not in manifest
    assert "split" not in manifest
    assert "compatibility" not in manifest
    assert not (tmp_path / "resolved_benchmark.json").exists()
