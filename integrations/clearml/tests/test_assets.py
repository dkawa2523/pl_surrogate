"""Offline file checks. Only the storage service is substituted."""

import json
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
from pl_field import read_task
from pl_field_clearml import assets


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
        self.source.write_text('{"cases":"meta/table.csv"}')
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
        initial = '{"cases":[{"id":"test","split":"test","truth":{"T":[[301,null]]}}]}'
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
        doc = assets.evaluation_input(**refs, work=self.root, effective=effective)
        self.assertEqual(read_task(doc)["seed"], 3)
        with np.load(doc.parent / rel) as data:
            np.testing.assert_equal(data["T"], [[301, np.nan]])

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
