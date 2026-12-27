"""Offline file checks. Only the storage service is substituted."""

import json
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
from pl_field import audit, fit, read_task, run_prediction
from pl_field_clearml import assets, reporting


class TestAssets(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "train.json"

    def publish(self):
        def store(folder, project, name, **kwargs):
            shutil.copytree(folder, self.root / name)
            return name

        with patch.object(assets, "register_dataset", side_effect=store):
            refs = assets.register_training(self.source, "project", "dev")

        def resolve(dataset_id, role):
            return self.root / dataset_id

        get = patch.object(assets, "fetch_dataset", side_effect=resolve)
        get.start()
        self.addCleanup(get.stop)
        return refs

    def test_split_csv_and_npz(self):
        self.source.write_text('{"inputs":["data"],"cases":"meta/table.csv"}')
        (self.root / "meta").mkdir()
        (self.root / "meta/table.csv").write_text(
            "id,split,maps,truth\na,train,x.npz,a.npz\nb,val,x.npz,b.npz\nc,test,y.npz,c.npz\n"
        )
        for i, name in enumerate(("a", "b", "c", "x", "y", "unrelated")):
            np.savez(self.root / f"{name}.npz", data=[i])
        refs = self.publish()
        dev = self.root / refs["dataset_id"]
        self.assertTrue((dev / "y.npz").is_file())
        self.assertFalse((dev / "unrelated.npz").exists())
        self.assertFalse((dev / "c.npz").exists())
        source = assets.evaluation_input(**refs, work=self.root)
        self.assertEqual(read_task(source), read_task(self.source))
        with np.load(source.parent / "c.npz") as d:
            np.testing.assert_array_equal(d["data"], [2])
        self.assertFalse((dev / "c.npz").exists())

        with self.assertRaisesRegex(ValueError, "development dataset"):
            assets.evaluation_input(**{**refs, "dataset_id": "wrong"}, work=self.root)
        (self.root / refs["test_dataset_id"] / "c.npz").write_bytes(b"replacement")
        with self.assertRaisesRegex(ValueError, "changed holdout"):
            assets.evaluation_input(**refs, work=self.root / "next")

    def test_inline_truth_is_moved_and_original_untouched(self):
        initial = '{"cases":[{"id":"test","split":"test","truth":{"T":[[301,null]],"allow_pickle":[[2,3]]}}]}'
        self.source.write_text(initial)
        with self.assertRaisesRegex(ValueError, "test truth"):
            assets.input_file(self.root, "train.json", training=True)
        refs = self.publish()
        prepared = read_task(self.root / "dev/train.json")
        rel = prepared["cases"][0]["truth"]
        self.assertFalse((self.root / "dev" / rel).exists())
        self.assertEqual(self.source.read_text(), initial)
        effective = self.root / "effective.json"
        effective.write_text(json.dumps({**prepared, "seed": 3}))
        with patch.object(assets, "fetch_dataset", return_value=self.root / "dev") as fetch:
            with self.assertRaisesRegex(ValueError, "training file changed"):
                assets.evaluation_input(**refs, work=self.root, effective=effective, source_digest="wrong")
            fetch.assert_called_once_with(refs["dataset_id"], "development")
        doc = assets.evaluation_input(**refs, work=self.root, effective=effective)
        self.assertEqual(read_task(doc)["seed"], 3)
        with np.load(doc.parent / rel) as data:
            np.testing.assert_equal(data["T"], [[301, np.nan]])
            np.testing.assert_equal(data["allow_pickle"], [[2, 3]])

    def test_line_teacher_keeps_holdout_separate_and_reports_observed_units(self):
        scan = dict(field="T", unit="K", spatial="profile",
                    section=dict(origin=[0, .5], basis=[[1, 0]], u=[0, .25, 1]))
        self.source.write_text(json.dumps(dict(
            grid=dict(x=[0, 1], y=[0, 1]), units={"power": "W"}, targets={"T": "K"},
            physical_scales={"T": 5}, teachers={"scan": scan},
            models={"trial": dict(kind="vector", epochs=1)},
            cases=[dict(id=str(i), split=split, conditions={"power": i},
                        truth={"scan": [4+i, 4.5+i, 6+i]})
                   for i, split in enumerate(("train", "train", "val", "test"))],
        )))
        refs = self.publish()
        dev = self.root / refs["dataset_id"] / refs["source_rel"]
        held = dev.parent / read_task(dev)["cases"][-1]["truth"]
        self.assertFalse(held.exists())
        run = self.root / "run"
        summary = fit(dev, run)
        logger = Mock()
        reporting.report(logger, "fit", summary, self.root)
        header, row = logger.report_table.call_args.kwargs["table_plot"]
        self.assertEqual(row[header.index("quantity")], "scan")
        self.assertEqual(row[header.index("unit")], "K")
        source = assets.evaluation_input(**refs, work=self.root)
        result = run_prediction(run, source, self.root / "test", test=True)
        metric = result["metrics"]["scan"]
        self.assertEqual((metric["unit"], metric["cases"], metric["count"]), ("K", 1, 3))
        self.assertFalse(held.exists())

    def test_volume_arrays_survive_holdout_transfer_and_report_axis_order(self):
        grid = dict(x=[0, .25, .75, 1], y=[0, 1, 2], z=[0, 2])
        initial = np.arange(24.).reshape(2, 3, 4) + 300
        distance = np.broadcast_to(np.array(grid["x"]) - .5, initial.shape)
        geometry = dict(sdf=dict(map="wall", inside="negative", boundary="outer wall"))
        np.savez(self.root / "initial.npz", T0=initial, wall=distance)
        self.source.write_text(json.dumps(dict(
            grid=grid, units={"T0": "K", "p": "W", "wall": "m"}, targets={"T": "K"},
            models={"temperature": dict(kind="coordinate", width=4, epochs=1)},
            cases=[dict(id=str(i), split=split, times=[.1, .4], conditions={"p": i},
                        maps="initial.npz", geometry=geometry,
                        truth={"T": np.stack([initial+i, initial+2*i]).tolist()})
                   for i, split in enumerate(("train", "train", "val", "test"))],
        )))
        refs = self.publish()
        dev = self.root / refs["dataset_id"] / refs["source_rel"]
        logger = Mock()
        reporting.report(logger, "audit", audit(dev), self.root)
        messages = [call.args[0] for call in logger.report_text.call_args_list]
        self.assertTrue(any("Grid z,y,x: [2, 3, 4]" in line for line in messages))
        self.assertTrue(any("outer wall" in line and "negative" in line for line in messages))
        source = assets.evaluation_input(**refs, work=self.root)
        with np.load(source.parent / "initial.npz") as known:
            np.testing.assert_array_equal(known["T0"], initial)
            np.testing.assert_array_equal(known["wall"], distance)
        with np.load(source.parent / read_task(source)["cases"][-1]["truth"]) as held:
            np.testing.assert_array_equal(held["T"], np.stack([initial+3, initial+6]))

    def test_generated_volume_is_transferred_as_parts_and_reported_without_external_maps(self):
        volume = dict(grid=dict(x=[0, 1], y=[0, 1], z=[0, .5, 1]), geometry=["geom_sdf"])
        rows = []
        for i, split in enumerate(("train", "train", "val", "test")):
            part = dict(shape="box", center=[.5, .5, .2 + .1*i], size=[.4, .4, .2])
            rows.append(dict(id=str(i), split=split, geometry=dict(parts={"core": part}),
                             truth={"T": [[300+i, 301+i], [300+i, 301+i]]}))
        self.source.write_text(json.dumps(dict(
            grid=dict(x=[0, 1], y=[0, 1]), targets={"T": "K"}, map_grids={"body": volume},
            surface=dict(origin=[0, 0, 0], basis=[[1, 0, 0], [0, 1, 0]]),
            models={"plane": dict(kind="coordinate", width=4, epochs=1)}, cases=rows,
        )))
        refs = self.publish()
        dev = self.root / refs["dataset_id"] / refs["source_rel"]
        self.assertEqual(read_task(dev)["cases"][-1]["geometry"], rows[-1]["geometry"])
        logger = Mock()
        reporting.report(logger, "audit", audit(dev), self.root)
        self.assertTrue(any("body" in c.args[0] and "geom_sdf" in c.args[0]
                            for c in logger.report_text.call_args_list))

    def test_refuse_outside_inputs_and_overlapping_labels(self):
        for obj in (
            {"cases": "../other.csv"},
            {"cases": [{"id": "a", "fields": "/outside.npz"}]},
            {"assemblies": {"foo": {"maps": {"load": "../other.npz"}}}},
        ):
            self.source.write_text(json.dumps(obj))
            with self.assertRaisesRegex(ValueError, "relative"):
                assets.input_file(self.root, "train.json")
        self.source.write_text(
            '{"cases":[{"id":"t","split":"test","truth":"y.npz","maps":"y.npz"}]}'
        )
        np.savez(self.root / "y.npz", y=2)
        with patch.object(assets, "register_dataset") as transfer:
            with self.assertRaisesRegex(ValueError, "share"):
                assets.register_training(self.source, "project", "data")
            (self.root / "input.npz").hardlink_to(self.root / "y.npz")
            self.source.write_text(json.dumps(dict(cases=[
                dict(id="a", split="train", truth="y.npz"),
                dict(id="b", split="val", maps="input.npz"),
            ])))
            with self.assertRaisesRegex(ValueError, "shared label"):
                assets.register_training(self.source, "project", "data")
            self.source.write_text(
                '{"cases":[{"id":"t","split":"Test","truth":"y.npz"}]}'
            )
            with self.assertRaisesRegex(ValueError, "split"):
                assets.register_training(self.source, "project", "data")
            transfer.assert_not_called()

    def test_failed_task_or_corrupt_artifact(self):
        self.source.write_text("original")
        parent = Mock(id="job")
        parent.upload_artifact.return_value = False
        with self.assertRaises(RuntimeError):
            assets.upload(parent, "outputs", self.source)
        item = Mock(metadata=parent.upload_artifact.call_args.kwargs["metadata"])
        item.get_local_copy.return_value = self.source
        parent.artifacts = {"outputs": item}
        with patch.object(assets.Task, "get_task", return_value=parent):
            parent.get_status.return_value = "failed"
            with self.assertRaisesRegex(ValueError, "did not complete"):
                assets.fetch_result("job", "outputs")
            parent.get_status.return_value = "completed"
            self.source.write_text("changed")
            with self.assertRaisesRegex(ValueError, "changed"):
                assets.fetch_result("job", "outputs")
