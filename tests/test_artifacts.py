"""Model release rules. No training or changes to the project's models."""
from argparse import Namespace
from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from src.artifacts import (OOF, MANIFEST, best_dir, data_hashes, load_official, promote,
                           protect, read_manifest, run_metadata, save_model, training_args, versions)


class OfficialModels(unittest.TestCase):
    def setUp(self):
        # promote() reports each release on the terminal. These tests only release to a temporary
        # folder, so silence it: "Official ... updated" here never refers to the project's models.
        quiet = redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        data = self.root / "train.csv"
        data.write_bytes(b"ID\n1\n")
        self.config = {"output": {"best_dir": str(self.root / "best")},
                       "data": {"train_path": str(data), "customers_path": str(data)}}
        self.best = best_dir(self.config)
        self.validation = {"data_sha256": data_hashes(self.config), "folds": [1]}
        self.versions = versions()

    def save(self, run, score, reg=False, replace=False, validation=None, local=False):
        meta = {"task": "regression" if reg else "classification", "run": run,
                "metric": "rmse" if reg else "f1", "mean": score,
                "validation": validation or self.validation, "versions": self.versions}
        bundle = {"run": run, "metadata": meta}
        oof = None if reg else pd.DataFrame({"model_run": [run]})
        if local:
            return save_model(Namespace(save_best=False), self.config, self.root / "local.joblib", bundle, oof)
        return promote(self.config, bundle, oof, replace)

    def test_tuned_parameter_columns_are_not_metrics(self):
        config = {**self.config, "cv": {"metrics": ["f1"], "label_horizon_days": 90}}
        raw = pd.DataFrame({"ID": [1, 2], "purchase_date": pd.to_datetime(["2023-01-01", "2024-01-01"])})
        fold = Namespace(y_train=pd.Series([1], index=[1]), y_val=pd.Series([0], index=[2]))
        scores = pd.DataFrame({"f1": [.75], "model__max_features": ["sqrt"], "inner_best": [.8]})
        row = {"run": "test", "model": "random_forest", "std": float("nan")}
        meta = run_metadata("classification", config, raw, [fold], scores, row, ["total"], {})
        self.assertEqual(meta["metrics"], {"f1": {"mean": .75, "std": None}})
        self.assertEqual(meta["fold_scores"][0]["model__max_features"], "sqrt")

    def test_flag_is_opt_in(self):
        self.assertFalse(training_args([]).save_best)
        self.assertEqual(training_args(["--save-best", "custom.yaml"]).config, "custom.yaml")
        self.save("first", .72)
        self.save("local", .95, local=True)
        self.assertTrue((self.root / "local.joblib").exists())
        self.assertEqual(load_official(self.config)[0]["run"], "first")

    def test_strict_opposite_directions_and_oof(self):
        self.save("a", .72)
        self.save("r", 100, reg=True)
        original = (self.best / OOF).read_bytes()
        self.assertFalse(self.save("b", .71))
        self.assertFalse(self.save("tie", .72, replace=True))
        self.assertFalse(self.save("bad", 101, reg=True))
        self.assertTrue(self.save("better", 99, reg=True))
        self.assertEqual((self.best / OOF).read_bytes(), original)
        self.assertTrue(self.save("c", .73))
        classification, regression, path = load_official(self.config)
        self.assertEqual((classification["run"], regression["run"]), ("c", "better"))
        self.assertEqual(pd.read_csv(path).model_run.tolist(), ["c"])

    def test_incompatible_requires_review(self):
        self.save("first", .8)
        changed = dict(self.validation, folds=[2])
        self.assertFalse(self.save("incompatible", .95, validation=changed))
        self.assertTrue(self.save("reviewed", .75, replace=True, validation=changed))
        self.assertEqual(read_manifest(self.best)["classification"]["run"], "reviewed")

    def test_incomplete_or_corrupt_never_uses_local(self):
        self.save("local", .9, local=True)
        with self.assertRaises(FileNotFoundError):
            load_official(self.config)
        self.save("first", .7)
        (self.best / OOF).write_text("wrong")
        with self.assertRaises(ValueError):
            load_official(self.config)
        with self.assertRaises(ValueError):
            protect(self.config, self.best / MANIFEST)

    def test_line_endings_and_changed_training_data(self):
        self.save("first", .7)
        path = Path(self.config["data"]["train_path"])
        path.write_bytes(b"ID\r\n1\r\n")
        load_official(self.config)
        path.write_bytes(b"ID\n2\n")
        with self.assertRaises(ValueError):
            load_official(self.config)

    def test_failed_manifest_publish_restores_all_files(self):
        self.save("a", .7)
        import os
        real = os.replace

        def interrupt(src, dst):
            if Path(src).name == MANIFEST:
                raise PermissionError("locked")
            real(src, dst)

        with patch("src.artifacts.os.replace", side_effect=interrupt), self.assertRaises(PermissionError):
            self.save("b", .8)
        self.assertEqual(load_official(self.config)[0]["run"], "a")
