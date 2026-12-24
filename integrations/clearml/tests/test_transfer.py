"""Restore actual pl-field packages on another path. Substitute only the server."""

import json
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import pl_field
from pl_field_clearml import assets, operations, pipelines, worker


class TransferTests(unittest.TestCase):
    def test_templates_and_submission_require_a_fixed_release(self):
        pins = "pl-field==0.2.0\npl-field-clearml==0.2.0\nclearml==2.4.2\ntorch==2.10.0+cpu"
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

    def test_all_candidates_portable_and_model_config_tampering_detected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, run, remote = root / "train.json", root / "run", root / "remote"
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
            pl_field.fit(source, run)
            storage = Mock(id="model", original_task="original")
            storage.update_weights_package.side_effect = lambda weights_path, **kw: (
                shutil.copytree(weights_path, remote)
            )
            storage.get_weights_package.return_value = remote
            with patch.object(assets, "OutputModel", return_value=storage):
                info = assets.upload_model(
                    Mock(id="original", output_uri="shared"), run
                )
            self.assertFalse((remote / "dense/validation.json").exists())
            receipt = root / "receipt.json"
            receipt.write_text(json.dumps({"operation": "fit", **info}))
            case = {"id": "new", "conditions": {"voltage": 1.5}}
            with (
                patch.object(assets, "InputModel", return_value=storage),
                patch.object(assets, "fetch_result", return_value=receipt),
            ):
                restored = assets.fetch_model(None, "model")
                for label in cfg["models"]:
                    first = pl_field.Predictor(run, label).predict(case)
                    other = pl_field.Predictor(restored, label).predict(case)
                    np.testing.assert_array_equal(
                        first["fields"]["phi"], other["fields"]["phi"]
                    )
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
