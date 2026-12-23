"""Run conference recipes from archived source/config bytes without overwriting runs."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "experiments/foundation/conference_reproduction/input_reference.json"
DEFAULT_MODELS = ["ffno", "deeponet_pod", "global_densemlp", "global_resmlp", "unet", "unetpp", "fno", "cno"]

_RESOLVE_CONFIG = """
import sys, yaml
from pathlib import Path
from plasma_surrogate.core.config import resolve_config_paths
original, base, destination, output = map(Path, sys.argv[1:])
cfg = resolve_config_paths(yaml.safe_load(original.read_text(encoding='utf-8')), base)
cfg['run_dir'] = str(output)
destination.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding='utf-8')
"""

_OBSERVE_RUNTIME = """
import importlib.metadata, json, platform, sys
import plasma_surrogate
report = {
    'package_file': plasma_surrogate.__file__, 'python': sys.version, 'executable': sys.executable,
    'platform': {key: getattr(platform, key)() for key in ('system', 'release', 'machine', 'processor')},
    'dependencies': {dist.metadata['Name']: dist.version for dist in importlib.metadata.distributions() if dist.metadata['Name']},
    'observation_scope': 'separate subprocess using the snapshot; not model training runtime flags',
}
try:
    import torch
    report['torch'] = {'version': torch.__version__, 'cuda_runtime': torch.version.cuda,
        'cudnn_version': torch.backends.cudnn.version() if torch.cuda.is_available() and torch.cuda.device_count() else None, 'cuda_available': torch.cuda.is_available(),
        'devices': [{'name': torch.cuda.get_device_name(i), 'capability': list(torch.cuda.get_device_capability(i)),
            'total_memory': torch.cuda.get_device_properties(i).total_memory} for i in range(torch.cuda.device_count())]}
except (ImportError, OSError, RuntimeError) as error:
    report['torch'] = {'unavailable_reason': repr(error)}
print(json.dumps(report))
"""


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _source_hashes(source_dir: Path) -> dict[str, str]:
    return {path.relative_to(source_dir).as_posix(): _sha256(path.read_bytes()) for path in sorted(source_dir.rglob("*.py"))}


def capture_campaign(config_paths: dict[str, Path], *, source_dir: Path | None = None) -> tuple[dict[str, bytes], dict[str, bytes]]:
    """Capture once before any model; reject edits during capture."""
    source_dir = source_dir or ROOT / "src/plasma_surrogate"
    sources = {path.relative_to(source_dir).as_posix(): path.read_bytes() for path in sorted(source_dir.rglob("*.py"))}
    configs = {name: path.read_bytes() for name, path in config_paths.items()}
    if not sources or _source_hashes(source_dir) != {name: _sha256(payload) for name, payload in sources.items()}:
        raise RuntimeError("Package source changed during campaign capture; retry after edits have finished")
    if any(path.read_bytes() != configs[name] for name, path in config_paths.items()):
        raise RuntimeError("Recipe YAML changed during campaign capture; retry after edits have finished")
    return sources, configs


def require_fresh_outputs(outputs: dict[str, Path], *, output_root: Path | None = None) -> None:
    if output_root is not None and output_root.exists() and (not output_root.is_dir() or any(output_root.iterdir())):
        raise FileExistsError(f"--output-root must be a new or empty campaign directory: {output_root}")
    if len(set(outputs.values())) != len(outputs):
        raise ValueError("Selected recipes must use distinct output directories")
    for output in outputs.values():
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            raise FileExistsError(f"Refusing to overwrite existing run: {output}. Use a new --output-root")


def write_snapshot(output: Path, sources: dict[str, bytes], config: bytes) -> Path:
    snapshot = output / "execution_source"
    for name, payload in sources.items():
        path = snapshot / "src/plasma_surrogate" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    (snapshot / "config.original.yaml").write_bytes(config)
    return snapshot


def snapshot_environment(snapshot: Path) -> dict[str, str]:
    return {**os.environ, "PYTHONPATH": str(snapshot / "src"), "PYTHONDONTWRITEBYTECODE": "1", "NVIDIA_TF32_OVERRIDE": "0"}


def run_campaign(recipes: list[dict], models: list[str], *, output_root: Path) -> None:
    by_model = {row["model"]: row for row in recipes}
    if not models or len(models) != len(set(models)) or set(models) - by_model.keys():
        raise ValueError("--models must select distinct frozen conference models")
    output_root = output_root.resolve()
    outputs = {model: output_root / model for model in models}
    require_fresh_outputs(outputs, output_root=output_root)
    config_paths = {model: (ROOT / by_model[model]["config"]).resolve() for model in models}
    sources, configs = capture_campaign(config_paths)
    source_hashes = {name: _sha256(payload) for name, payload in sources.items()}
    campaign_digest = _sha256(json.dumps(source_hashes, sort_keys=True).encode())

    for model in models:
        output = outputs[model]
        require_fresh_outputs({model: output})
        snapshot = write_snapshot(output, sources, configs[model])
        environment = snapshot_environment(snapshot)
        resolved = snapshot / "config.resolved.yaml"
        command = [sys.executable, "-m", "plasma_surrogate", "fit", "--config", str(resolved)]
        record = {
            "model": model, "command": command, "working_directory": str(snapshot),
            "started_utc": datetime.now(timezone.utc).isoformat(), "status": "preparing",
            "source_sha256": {f"src/plasma_surrogate/{name}": digest for name, digest in source_hashes.items()},
            "snapshot": {"directory": str(snapshot), "campaign_source_sha256": campaign_digest,
                "original_config_path": str(config_paths[model]), "original_config_sha256": _sha256(configs[model])},
            "precision_environment": {name: environment[name] for name in ("NVIDIA_TF32_OVERRIDE", "CUDA_VISIBLE_DEVICES") if name in environment},
            "external_data": "Referenced by resolved absolute paths; data bytes are not copied into the source snapshot",
        }
        record_path = output / "execution.json"

        def save_record():
            record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")

        save_record()
        start = time.monotonic()
        try:
            subprocess.run([sys.executable, "-c", _RESOLVE_CONFIG, str(snapshot / "config.original.yaml"),
                str(config_paths[model].parent), str(resolved), str(output)], cwd=snapshot, env=environment, check=True, capture_output=True, text=True)
            record["snapshot"]["resolved_config_sha256"] = _sha256(resolved.read_bytes())
            probe = subprocess.run([sys.executable, "-c", _OBSERVE_RUNTIME], cwd=snapshot, env=environment, check=True, capture_output=True, text=True)
            record["runtime_observation"] = json.loads(probe.stdout)
            package_file = Path(record["runtime_observation"]["package_file"]).resolve()
            if not package_file.is_relative_to(snapshot / "src"):
                raise RuntimeError(f"Package import escaped the frozen snapshot: {package_file}")
            record["status"] = "running"
            save_record()
            print(f"Starting {model}: {by_model[model]['epochs']} epochs from {campaign_digest}", flush=True)
            with (output / "execution.log").open("w", encoding="utf-8") as log:
                result = subprocess.run(command, cwd=snapshot, env=environment, stdout=log, stderr=subprocess.STDOUT)
            record["exit_code"] = result.returncode
            result.check_returncode()
            after = _source_hashes(snapshot / "src/plasma_surrogate")
            record["source_files_changed_during_execution"] = [name for name in sorted(source_hashes.keys() | after.keys()) if source_hashes.get(name) != after.get(name)]
            if record["source_files_changed_during_execution"]:
                raise RuntimeError("Frozen package source was modified during execution")
            runtime_config = output / "resolved_config.yaml"
            if runtime_config.is_file():
                payload = runtime_config.read_bytes()
                (snapshot / "config.runtime_resolved.yaml").write_bytes(payload)
                record["snapshot"]["runtime_resolved_config_sha256"] = _sha256(payload)
            record["status"] = "succeeded"
        except Exception as error:
            record["status"] = "failed"
            record["error"] = repr(error)
            if isinstance(error, subprocess.CalledProcessError):
                record["exit_code"] = error.returncode
                record["preparation_stderr"] = error.stderr
            raise
        finally:
            record.update(completed_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic() - start)
            save_record()
            print(f"Finished {model}: {record['status']}, elapsed={record['elapsed_seconds']:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs/rebuild_20261221/production/foundation/conference_fixed",
                        help="New campaign root; numerical recipe settings are preserved")
    args = parser.parse_args()
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    run_campaign(reference["models"], args.models, output_root=args.output_root)


if __name__ == "__main__":
    main()
