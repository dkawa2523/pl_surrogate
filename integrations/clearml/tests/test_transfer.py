"""Restore actual pl-field packages on another path. Substitute only the server."""

import json
import shutil
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import pl_field
from pl_field_clearml import __main__ as cli, assets, operations, pipelines, worker


class TransferTests(unittest.TestCase):
    def test_templates_and_submission_require_a_fixed_release(self):
        pins = "pl-field==0.2.10\npl-field-clearml==0.2.3\nclearml==2.4.2\ntorch==2.10.0+cpu"
        inputs = {"dataset_id": "dev", "source_rel": "train.json"}
        plan = {
            "fit": dict(template="fit", queue="cpu", **inputs),
            "evaluate": dict(template="evaluate", queue="test", test_dataset_id="held"),
        }
        tasks = {key: Mock() for key in plan}
        for key, task in tasks.items():
            task.data.script = Mock(
                entry_point=f"-m pl_field_clearml run {key}",
                repository="https://example.org/repo.git",
                version_num="a" * 40, diff="", requirements={"pip": pins},
            )
        with (
            patch.object(pipelines.Task, "running_locally", return_value=True),
            patch.object(pipelines.Task, "get_task", side_effect=lambda task_id: tasks[task_id]),
            patch.object(pipelines, "PipelineController") as controller,
            patch.object(pipelines.Task, "clone", return_value=Mock(id="job")),
            patch.object(pipelines.Task, "enqueue", return_value=Mock(queued=0)),
        ):
            control = controller.return_value
            control.connect_configuration.return_value = plan
            second = tasks["evaluate"].data.script
            second.version_num = "b" * 40
            with self.assertRaises(ValueError):
                pipelines.pipeline("fit-evaluate", plan, "local")
            second.version_num = "a" * 40
            second.requirements = {"pip": pins.replace("+cpu", "+cu130")}
            with self.assertRaises(ValueError):
                pipelines.pipeline("fit-evaluate", plan, "local")
            control.start_locally.assert_not_called()
            second.requirements = {"pip": pins}
            pipelines.pipeline("fit-evaluate", plan, "local")
            control.start_locally.assert_called_once()
            with self.assertRaises(RuntimeError):
                pipelines.submit("fit", "fit", "cpu", {"Inputs": inputs}, None)

    def test_training_override_and_all_candidates_portable(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dev, run, remote = root / "dataset", root / "run", root / "remote"
            source = dev / "sub/train.json"
            source.parent.mkdir(parents=True)
            rows = [
                {
                    "id": str(v),
                    "split": "val" if v == 2 else "train",
                    "conditions": {"voltage": v},
                    "truth": {"phi": [[0, v], [0, v]]},
                }
                for v in (1, 3, 2)
            ]
            cfg = {
                "grid": {"x": [0, 1], "y": [0, 1]},
                "units": {"voltage": "V"},
                "targets": {"phi": "V"},
                "models": {
                    "dense": {"kind": "mlp", "epochs": 1},
                    "basis": {"kind": "pod", "rank": 1, "epochs": 1},
                },
                "cases": rows,
            }
            source.write_text(json.dumps(cfg))
            override = root / "edited.json"
            override.write_text(json.dumps({**cfg, "seed": 9}))
            task = Mock(id="fit", output_uri="shared", artifacts={})
            task.get_status.return_value = "completed"
            task.connect_configuration.return_value = override

            def upload(name, artifact_object, metadata, **kw):
                item = Mock(metadata=metadata)
                item.get_local_copy.return_value = artifact_object
                task.artifacts[name] = item
                return True

            task.upload_artifact.side_effect = upload
            storage = Mock(id="model", original_task=task.id)
            storage.update_weights_package.side_effect = lambda weights_path, **kw: (
                shutil.copytree(weights_path, remote)
            )
            storage.get_weights_package.return_value = remote

            def export(key):
                argv = ["pl-field-clearml", "export-result", task.id, key, "-o", str(root / key)]
                with patch("sys.argv", argv), patch("builtins.print"):
                    cli.main()
                return root / key / f"{key}.json"

            with (
                patch.object(assets.Task, "is_offline", return_value=False),
                patch.object(assets.Task, "get_task", return_value=task),
                patch.object(assets, "fetch_dataset", return_value=dev),
                patch.object(assets, "OutputModel", return_value=storage),
                patch.object(assets, "InputModel", return_value=storage),
            ):
                refs = dict(
                    dataset_id="dev", source_rel="sub/train.json", training_config="TrainingJSON"
                )
                operations.execute(task, "fit", refs, root, override=override)
                info = json.loads(export("outputs").read_bytes())
                cfg_copy = shutil.copytree(dev, root / "copy") / info["source_rel"]
                shutil.copyfile(export("effective_input"), cfg_copy)
                self.assertEqual(sha256(cfg_copy.read_bytes()).hexdigest(), info["source_digest"])
                self.assertEqual(pl_field.read_task(cfg_copy)["seed"], 9)
                self.assertNotIn("seed", pl_field.read_task(source))
                self.assertEqual(pl_field.audit(cfg_copy), pl_field.audit(override))
                restored = assets.fetch_model(None, info["model_id"])
                for folder, root_file, detail in (
                    (restored, "model.json", "weights.npz"),
                    (root / "validation", "summary.json", "validation.json"),
                ):
                    self.assertEqual(
                        {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()},
                        {root_file, *(f"{label}/{detail}" for label in cfg["models"])},
                    )
                case = {"id": "new", "conditions": {"voltage": 1.5}}
                for label in cfg["models"]:
                    first = pl_field.Predictor(run, label).predict(case)
                    other = pl_field.Predictor(restored, label).predict(case)
                    np.testing.assert_array_equal(
                        first["fields"]["phi"], other["fields"]["phi"]
                    )
                task.artifacts["effective_input"].get_local_copy().write_text("{}")
                with self.assertRaisesRegex(ValueError, "changed effective_input"):
                    export("effective_input")
                (remote / "model.json").write_text("{}")
                with self.assertRaises(ValueError):
                    assets.fetch_model(None, "model")

    def test_no_winner_never_retrieves_holdout(self):
        refs = {"fit_task_id": "training", "test_dataset_id": "secret"}
        with (
            TemporaryDirectory() as tmp,
            patch.object(assets, "fit_outputs", return_value={"selected": None}),
            patch.object(assets, "evaluation_input") as fetch,
        ):
            with self.assertRaisesRegex(ValueError, "did not select"):
                operations.execute(Mock(), "evaluate", refs, Path(tmp))
            fetch.assert_not_called()

    def test_failed_transfer_is_not_a_completed_import(self):
        task = Mock(output_uri="shared")
        with (
            patch.object(worker.Task, "init", return_value=task),
            patch.object(
                assets, "upload_model", side_effect=OSError("storage failure")
            ),
            self.assertRaises(OSError),
        ):
            worker.run("import-model", {}, project="local", local_model=Path("."))
        task.mark_failed.assert_called_once()
        task.close.assert_not_called()
