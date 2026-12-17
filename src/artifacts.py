"""Separate experimental fits from reviewed models shared by the team."""
import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib

FILES = {"classification": "model.joblib", "regression": "regression.joblib"}
METRICS = {"classification": "f1", "regression": "rmse"}
OOF = "oof_predictions.csv"
MANIFEST = "metadata.json"
ROOT = Path(__file__).resolve().parents[1]


def training_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("config", nargs="?", default="config.yaml")
    parser.add_argument("--save-best", action="store_true", help="Offer this run for official use.")
    parser.add_argument("--replace-incompatible", action="store_true",
                        help="With --save-best, start a new baseline after reviewing a validation change.")
    args = parser.parse_args(argv)
    if args.replace_incompatible and not args.save_best:
        parser.error("--replace-incompatible requires --save-best")
    return args


def best_dir(config):
    return Path(config["output"].get("best_dir", "models/best"))


def protect(config, path):
    """Neither an experiment nor a CSV export may overwrite a shared artifact."""
    dest = Path(path)
    root = best_dir(config)
    if dest.resolve().is_relative_to(root.resolve()) or any(
        dest.exists() and p.exists() and dest.samefile(p)
        for p in (root / name for name in (*FILES.values(), OOF, MANIFEST))
    ):
        raise ValueError(f"{path} is reserved for official models. Choose a different output path.")


def check_outputs(config):
    output = config["output"]
    client = config.get("client") or {}
    for path in (output.get("model_path"), output.get("scoreboard"), output.get("regression_scoreboard"),
                 output.get("results_dir"), output.get("regression_results_dir"),
                 client.get("regression_model_path"), client.get("oof_path")):
        if path:
            protect(config, path)


def digest(path):
    path = Path(path)
    content = path.read_bytes()
    if path.suffix in (".csv", ".py"):
        content = content.replace(b"\r\n", b"\n")  # Git checkouts on Windows and macOS
    return hashlib.sha256(content).hexdigest()


def data_hashes(config):
    return {key: digest(config["data"][key]) for key in ("train_path", "customers_path")}


def versions():
    result = {"python": platform.python_version()}
    for package in ("scikit-learn", "joblib", "pandas", "numpy", "scipy", "optuna", "category-encoders",
                    "xgboost", "catboost", "lightgbm", "shap", "lime", "streamlit", "PyYAML"):
        try:
            result[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    return result


def provenance():
    def git(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), *args], stderr=subprocess.DEVNULL,
                                       text=True, timeout=5).strip()
    try:
        commit = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain", "--", "*.py", "config.yaml"))
    except (OSError, subprocess.SubprocessError):
        commit = dirty = None  # running from the delivery zip
    sources = [ROOT / "main.py", ROOT / "main_regression.py", *sorted((ROOT / "src").glob("*.py"))]
    return {"commit": commit, "uncommitted_code": dirty,
            "source_sha256": {p.relative_to(ROOT).as_posix(): digest(p) for p in sources}}


def split_info(target, dates):
    period = dates.loc[target.index]
    # Include the exact IDs and recovered targets, not only counts and date ranges.
    contents = target.to_csv(header=False, lineterminator="\n").encode()
    return {"rows": len(target), "start": str(period.min().date()), "end": str(period.max().date()),
            "sha256": hashlib.sha256(contents).hexdigest()}


def run_metadata(task, config, raw, folds, scores, row, features, params):
    cv = dict(config["cv"])
    if task == "regression":
        cv.update(config["regression"].get("cv") or {})
    dates = raw.set_index("ID").purchase_date
    splits = [{"train": split_info(f.y_train, dates), "validation": split_info(f.y_val, dates)} for f in folds]
    validation = {"data_sha256": data_hashes(config), "folds": splits,
                  "label_horizon_days": cv["label_horizon_days"],
                  "gap_rows_as_history": cv.get("gap_rows_as_history", True),
                  "protocol": "temporal-outer-mean-v1"}
    metric = METRICS[task]
    # Optuna also adds columns such as model__max_features="sqrt" to the fold table.
    names = (["rmse", "mae", "r2"] if task == "regression"
             else list(dict.fromkeys([*cv["metrics"], "f1"])))
    metrics = {k: {"mean": float(scores[k].mean()), "std": float(scores[k].std(ddof=1))}
               for k in names}
    result = {"task": task, "run": row["run"], "model": row["model"], "metric": metric,
              **metrics[metric], "metrics": metrics, "threshold": row.get("threshold"), "features": features,
              "config": config, "validation": validation, "fold_scores": scores.to_dict("records"),
              "versions": versions(), "git": provenance(), "tuned_params": params, "scoreboard": row}
    # With one fold the sample standard deviation is undefined. Store JSON null.
    def serializable(value):
        if isinstance(value, dict):
            return {k: serializable(v) for k, v in value.items()}
        if isinstance(value, (tuple, list)):
            return [serializable(v) for v in value]
        if hasattr(value, "item"):
            value = value.item()
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    return serializable(result)


def read_manifest(root):
    path = root / MANIFEST
    if not path.exists():
        if any((root / name).exists() for name in (*FILES.values(), OOF)):
            raise ValueError(f"Missing {path}. Restore the complete official model directory.")
        return {}
    result = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(result, dict) or set(result) - FILES.keys():
        raise ValueError(f"Invalid official model manifest at {path}.")
    for task, name in FILES.items():
        if task not in result:
            if (root / name).exists() or (task == "classification" and (root / OOF).exists()):
                raise ValueError(f"Unregistered {task} files in {root}.")
            continue
        entry = result[task]
        expected = {name, OOF} if task == "classification" else {name}
        required = {"run", "mean", "versions", "validation", "files"}
        if (not isinstance(entry, dict) or not required.issubset(entry)
                or entry.get("metric") != METRICS[task] or set(entry["files"]) != expected):
            raise ValueError(f"Invalid {task} metadata in {path}.")
        for filename, sha in entry["files"].items():
            if not (root / filename).is_file() or digest(root / filename) != sha:
                raise ValueError(f"Missing or mismatched {root / filename}. Restore the files from the same commit.")
    return result


def decision(old, new, replace):
    if new["mean"] is None or not math.isfinite(new["mean"]):
        raise ValueError("Cannot promote a non-finite score.")
    if not old:
        return True, "first official run"
    if old["validation"] != new["validation"]:
        if replace:
            return True, "new baseline after validation change"
        return False, ("WARNING: different data, folds or history policy. Review before using "
                       "--save-best --replace-incompatible")
    improved = new["mean"] > old["mean"] if new["metric"] == "f1" else new["mean"] < old["mean"]
    return improved, "improved" if improved else "no improvement"


def install(root, stage, names):
    # Publish the manifest last. Readers reject a mix of old and new files.
    done = []
    try:
        for name in names:
            dest = root / name
            if dest.exists():
                shutil.copyfile(dest, stage / (name + ".bak"))
            os.replace(stage / name, dest)
            done.append(name)
    except OSError:
        for name in reversed(done):
            backup = stage / (name + ".bak")
            if backup.exists():
                os.replace(backup, root / name)
            else:
                (root / name).unlink()
        raise


def promote(config, bundle, oof, replace):
    root = best_dir(config)
    root.mkdir(parents=True, exist_ok=True)
    info = bundle["metadata"]
    task = info["task"]
    lock = root / ".updating"
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise RuntimeError(f"Official model update already in progress at {root}.") from exc
    try:
        manifest = read_manifest(root)
        old = manifest.get(task)
        update, reason = decision(old, info, replace)
        if not update:
            print(f"{reason}. Best model kept: run {old['run']} ({old['metric']} {old['mean']:.6f}).")
            return False
        with TemporaryDirectory(dir=root) as tmp:
            stage = Path(tmp)
            names = [FILES[task]]
            joblib.dump(bundle, stage / names[0], compress=3)
            if task == "classification":
                if oof is None or oof.empty or not oof.model_run.eq(info["run"]).all():
                    raise ValueError("Official classifier requires matching validation predictions.")
                oof.to_csv(stage / OOF, index=False)
                names.append(OOF)
            manifest[task] = dict(info, files={name: digest(stage / name) for name in names})
            (stage / MANIFEST).write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            names.append(MANIFEST)
            for name in names:
                size = (stage / name).stat().st_size
                if size >= 100 * 1024**2:
                    raise ValueError(f"{name} is too large for Git. Review Git LFS before promotion.")
                print(f"{name}: {size / 1024**2:.2f} MiB")
            install(root, stage, names)
        print(f"Official {task} updated ({reason}): run {info['run']}, {info['metric']} {info['mean']:.6f}.")
        return True
    finally:
        lock.rmdir()


def save_model(args, config, path, bundle, oof=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    if args.save_best:
        promote(config, bundle, oof, args.replace_incompatible)
    else:
        print("Local experiment saved. Official models unchanged.")


def load_official(config):
    root = best_dir(config)
    manifest = read_manifest(root)
    if "classification" not in manifest:
        raise FileNotFoundError(f"No official classifier in {root}. Restore it or run python main.py --save-best.")
    hashes = data_hashes(config)
    models = {}
    for task, info in manifest.items():
        if info["validation"]["data_sha256"] != hashes:
            raise ValueError(f"The {task} model needs the train.csv and clientes.csv used during its training.")
        saved = info["versions"]["scikit-learn"]
        if saved != metadata.version("scikit-learn"):
            raise ValueError(f"Official {task} requires scikit-learn=={saved}. Check the active environment.")
        bundle = joblib.load(root / FILES[task])
        recorded = {k: v for k, v in info.items() if k != "files"}
        if bundle.get("run") != info["run"] or bundle.get("metadata") != recorded:
            raise ValueError(f"{task} metadata does not match the saved model.")
        models[task] = bundle
    return models["classification"], models.get("regression"), root / OOF
