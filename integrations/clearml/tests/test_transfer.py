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
from pl_field_clearml import __main__ as cli, assets, operations, pipelines, reporting, worker


class TransferTests(unittest.TestCase):
    def test_templates_and_submission_require_a_fixed_release(self):
        pins = "pl-field==0.2.16\npl-field-clearml==0.2.9\nclearml==2.4.2\ntorch==2.10.0+cpu"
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
                    "kernel": {"kind": "rbf", "ridge": 1.e-6},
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
                for change in ({"targets": {"phi": "kV"}}, {"measure": "axisymmetric"},
                               {"grid": {"x": [0, 2], "y": [0, 1]}}, {"cases": rows[::-1]},
                               {"teachers": {"line": {"field": "phi"}}},
                               {"surface": {"origin": [0, 0, .25], "basis": [[1, 0, 0], [0, 1, 0]]}},
                               {"map_grids": {"volume": {"maps": ["T0"]}}}):
                    altered = root / "changed.json"
                    altered.write_text(json.dumps({**cfg, **change}))
                    with self.assertRaisesRegex(ValueError, "training override"):
                        operations.execute(task, "fit", refs, root, override=altered)
                task.connect_configuration.assert_not_called()
                summary, _ = operations.execute(task, "fit", refs, root, override=override)
                logger = Mock()
                reporting.report(logger, "fit", summary, root)
                singles = dict(call.args for call in logger.report_single_value.call_args_list)
                self.assertIn("kernel/training/loss", singles)
                self.assertEqual(singles["kernel/validation/score"], summary["models"]["kernel"]["score"])
                self.assertNotIn("kernel/best_epoch", singles)
                self.assertEqual(singles["dense/best_epoch"], 1)
                info = json.loads(export("outputs").read_bytes())
                cfg_copy = shutil.copytree(dev, root / "copy") / info["source_rel"]
                shutil.copyfile(export("effective_input"), cfg_copy)
                self.assertEqual(sha256(cfg_copy.read_bytes()).hexdigest(), info["source_digest"])
                self.assertEqual(pl_field.read_task(cfg_copy)["seed"], 9)
                self.assertNotIn("seed", pl_field.read_task(source))
                self.assertEqual(pl_field.audit(cfg_copy), pl_field.audit(override))
                restored = assets.fetch_model(None, info["model_id"])
                model_info = json.loads((restored / "model.json").read_bytes())
                self.assertNotIn("epochs", model_info["models"]["dense"])
                self.assertNotIn("ridge", model_info["models"]["kernel"])
                trace = json.loads((root / "validation/kernel/validation.json").read_bytes())
                self.assertEqual(trace["options"]["ridge"], 1.e-6)
                for folder, validation in ((restored, False), (root / "validation", True)):
                    self.assertEqual(
                        {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()},
                        set(pl_field.fit_files(model_info, validation=validation)),
                    )
                    self.assertFalse(any(p.name == "train.json" for p in folder.rglob("*")))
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

    def test_features_without_teachers_and_paired_result_after_transfer(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dev = root / "dev"
            dev.mkdir()
            source = dev / "train.json"
            case = dict(id="new", conditions={"V": 2})
            cfg = dict(grid=dict(x=[0, 1], y=[0, 1]), units={"V": "V"}, targets={"u": "V"},
                       models={"fit": dict(kind="rbf")},
                       cases=[dict(case, split="test", truth="withheld.npz")])
            source.write_text(json.dumps(cfg))
            with (patch.object(assets, "fetch_dataset", return_value=dev),
                  patch.object(assets, "upload") as send):
                inputs = dict(dataset_id="dev", source_rel=source.name)
                raw, _ = operations.execute(Mock(), "features", inputs, root)
                send.assert_called_once()
                with np.load(send.call_args.args[2] / raw["cases"][0]["file"]) as data:
                    self.assertEqual(data.files, ["V"])
                self.assertNotIn("truth", json.dumps(raw))
                cfg["cases"] = [
                    dict(id=str(i), split="val" if i == 2 else "train", conditions={"V": i},
                         truth={"u": [[0, i], [0, i]]}) for i in (1, 3, 2)
                ]
                source.write_text(json.dumps(cfg))
                pl_field.fit(source, root / "fit")
                source.write_text(json.dumps(dict(cases=[case])))
                result = pl_field.run_prediction(root / "fit", source, root / "pred")
                name = result["cases"][0]["file"]
                shutil.copyfile(root / "pred" / name, dev / "copy.npz")
                source.write_text(json.dumps(dict(cases=[dict(case, truth="copy.npz")])))
                with patch.object(assets, "fetch_result", return_value=root / "pred"):
                    paired, _ = operations.execute(Mock(), "score", dict(inputs, result_task_id="p"), root)
                self.assertEqual(paired["provenance"]["new"]["status"], "self_reference")
                self.assertEqual(paired["independent_metrics"], {})
                logger = Mock()
                reporting.report(logger, "score", paired, root)
                self.assertIn("self_reference", logger.report_table.call_args.kwargs["table_plot"][1])

    def test_external_volume_measurement_after_transfer(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "inputs"
            (data / "fields").mkdir(parents=True)
            temperature = np.arange(8, dtype=float).reshape(2, 2, 2)
            temperature[0, 0, 0] = np.nan  # Required by the first point on the plane.
            np.savez(data / "fields/T.npz", T=temperature)
            (data / "fields.json").write_text(json.dumps(dict(
                grid=dict(x=[0, 1], y=[0, 1], z=[0, 1]), targets={"T": "K"},
                cases=[dict(id="cube", fields="fields/T.npz")],
            )))
            section = dict(origin=[0, 0, 0.25], basis=[[1, 0, 0.25], [0, 1, 0.5]],
                           u=[0, 0.5, 1], v=[0, 1])
            rule = dict(field="T", spatial="profile", section=section)
            request = data / "measure.json"
            request.write_text(json.dumps(dict(observations={"plane": rule})))
            local = pl_field.measure(data, request, root / "local")
            copy = shutil.copytree(data, root / "remote")
            task = Mock(id="job")
            refs = dict(dataset_id="volume", source_rel=request.name,
                        result_key="external", result_task_id="")
            with patch.object(assets, "fetch_dataset", return_value=copy):
                remote, receipt = operations.execute(task, "measure", refs, root)
            self.assertEqual(remote, local)
            upload = task.upload_artifact.call_args.kwargs
            artifact = Mock(metadata=upload["metadata"])
            artifact.get_local_copy.return_value = shutil.copytree(
                upload["artifact_object"], root / "export"
            )
            task.artifacts = {upload["name"]: artifact}
            task.get_status.return_value = "completed"
            with patch.object(assets.Task, "get_task", return_value=task):
                restored = assets.fetch_result(task.id, receipt["artifact"])
            self.assertEqual(json.loads((restored / "summary.json").read_bytes()), local)
            logger = Mock()
            reporting.report(logger, "measure", remote, root)
            rows = logger.report_table.call_args.kwargs["table_plot"]
            self.assertIn(["cube", "plane", "K", False, "2 × 3"], rows)

    def test_search_reports_only_linked_changes_with_explicit_comparison(self):
        logger = Mock()
        previous = dict(id="legacy", identifiable=True, inactive=[])
        reporting.report(logger, "search", dict(candidates=[previous]), None)
        logger.report_table.assert_not_called()
        pair = dict(individual_unavailable={"left": "gap", "right": "overlap"})
        summary = dict(candidates=[
            dict(pair, id="moved", joint_input_changed=True, identifiable=True),
            dict(pair, id="same", joint_input_changed=False, identifiable=False),
            dict(pair, id="unknown", joint_input_changed=None, identifiable=False),
        ])
        reporting.report(logger, "search", summary, None)
        _, moved, same, unknown = logger.report_table.call_args.kwargs["table_plot"]
        self.assertEqual(moved, ["moved", "left, right", True, True])
        self.assertEqual(same[2], False)
        self.assertEqual(unknown[2], "unknown")

    def test_confirm_displays_reported_denominators_only(self):
        logger = Mock()
        summary = dict(candidates=[], incomplete=4, comparable=4,
                       false_accepts=["a"], missed=["b"])
        reporting.report(logger, "confirm", summary, None)
        old = dict(call.args for call in logger.report_single_value.call_args_list)
        self.assertNotIn("confirm/predicted_feasible", old)
        summary.update(best="a", front=["a"], confirmation_counts={"complete": 1, "partial": 1, "none": 1, "unverified": 2},
                       predicted_feasible=3, reference_feasible=3, independent_comparison=dict(
                           comparable=1, best="b", front=["b"], false_accepts=[], missed=["b"],
                           predicted_feasible=0, reference_feasible=1,
                       ))
        peak = dict(unit="K", predicted_delta=-.5, delta=.25, delta_error=-.75)
        summary["candidates"] = [dict(model_input_changed=True, loads={"b/hot": {"peak": peak}})]
        reporting.report(logger, "confirm", summary, None)
        self.assertIn(["b/hot", "peak", "K", True, -.5, .25, -.75],
                      logger.report_table.call_args.kwargs["table_plot"])
        values = dict(call.args for call in logger.report_single_value.call_args_list)
        messages = [call.args[0] for call in logger.report_text.call_args_list]
        self.assertTrue(any("Independent best: b" in text for text in messages))
        self.assertTrue(any("All matched references best: a" in text for text in messages))
        self.assertEqual(values["confirm/confirmation/partial"], 1)
        self.assertEqual(values["confirm/predicted_feasible"], 3)
        self.assertEqual(values["confirm/independent/predicted_feasible"], 0)
        self.assertEqual(values["confirm/independent/reference_feasible"], 1)

    def test_missing_or_inconsistent_winner_never_retrieves_holdout(self):
        refs = {"fit_task_id": "training", "test_dataset_id": "secret"}
        with (
            TemporaryDirectory() as tmp,
            patch.object(assets, "fit_outputs", return_value={"selected": None}) as receipt,
            patch.object(assets, "fetch_model", return_value=Path(tmp)) as model,
            patch.object(assets, "evaluation_input") as fetch,
        ):
            with self.assertRaisesRegex(ValueError, "did not select"):
                operations.execute(Mock(), "evaluate", refs, Path(tmp))
            model.assert_not_called()
            receipt.return_value = dict(selected="a", model_id="m", package_digest="v", source_digest=None)
            with self.assertRaisesRegex(ValueError, "digest"):
                operations.execute(Mock(), "evaluate", refs, Path(tmp))
            receipt.return_value["source_digest"] = "d"
            (Path(tmp) / "model.json").write_text(json.dumps(dict(selected="b", models={"a": {}, "b": {}})))
            with self.assertRaisesRegex(ValueError, "model selection"):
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
