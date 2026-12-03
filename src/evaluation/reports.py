from src.evaluation.protocol import EVAL_BATCH_SIZE
import hashlib
import json
import os
import re
import subprocess
import zipfile
from pathlib import Path

EVAL_ARCHIVE = "validation-test-results.zip"
EVAL_SCHEMA = 1


import shutil
import tempfile
from src.pipeline.artifacts import artifact_dataset_id


def eval_source_id(value):
    value = value.strip().removeprefix("https://www.kaggle.com/datasets/").rstrip("/").lower()
    if value and not re.fullmatch(r"[a-z0-9_-]+/[a-z0-9-]+", value):
        raise ValueError("Use owner/dataset-slug or the Kaggle dataset URL in EVAL_RESULT_SOURCES.")
    return value


def eval_result_slug(checkpoint_slug):
    suffix = "-val-test"
    stem = checkpoint_slug.removesuffix("-checkpoint")
    if len(stem + suffix) > 50:
        digest = hashlib.sha256(stem.encode()).hexdigest()[:10]
        stem = stem[:29].rstrip("-") + "-" + digest
    return stem + suffix


def eval_json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def eval_file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def eval_kaggle(args, timeout=300):
    env = os.environ.copy()
    if not env.get("KAGGLE_API_TOKEN"):
        try:
            from kaggle_secrets import UserSecretsClient

            token = UserSecretsClient().get_secret("KAGGLE_API_TOKEN")
            if token:
                env["KAGGLE_API_TOKEN"] = token
        except Exception:
            pass  # The CLI can also use its existing credentials.
    return subprocess.run(
        ["kaggle", "datasets", *args], env=env, capture_output=True, text=True, timeout=timeout
    )


def eval_validate_report(names, metadata, identity, checkpoint_hash, checkpoint_source):
    if len(set(names)) != len(names) or any(
        not re.fullmatch(r"[A-Za-z0-9_-]+\.(?:json|csv|png|npz)", name) for name in names
    ):
        raise ValueError("Unexpected report layout.")
    for key, value in identity.items():
        if key in {"config", "history"} and value is None:
            continue
        if metadata.get(key) != value:
            raise ValueError(f"Different evaluation {key}.")
    if not re.fullmatch(r"[a-f0-9]{64}", metadata["checkpoint_sha256"]):
        raise ValueError("Report has no checkpoint fingerprint.")
    if checkpoint_hash and metadata["checkpoint_sha256"] != checkpoint_hash:
        raise ValueError("Different checkpoint weights.")
    if (
        checkpoint_source
        and metadata.get("checkpoint_dataset") != checkpoint_source
        and not checkpoint_hash
    ):
        raise ValueError("Different checkpoint dataset.")
    run_id = identity["run"]
    required = {
        "report.json",
        "comparison.csv",
        "calibration_scores.csv",
        "training_config.json",
        "review.json",
        "review_arrays.npz",
        f"{run_id}_test_scores.csv",
    }
    if identity["stage"] == 1:
        required.update(("profile.json", "paper_references.json"))
    else:
        required.update(
            f"{run_id}_{suffix}"
            for suffix in ("per_digit.csv", "scores_by_digit.png", "roc.png", "outcomes.png")
        )
    if not required <= set(names):
        raise ValueError("Report is missing evaluation files.")


def eval_unpack_report(source, output, identity, checkpoint_hash, checkpoint_source):
    if source.is_dir():
        files = [
            path
            for path in source.iterdir()
            if path.is_file()
            and path.suffix in {".json", ".csv", ".png", ".npz"}
            and not path.name.startswith(".")
        ]
        metadata = json.loads((source / "report.json").read_text())
        eval_validate_report(
            [path.name for path in files], metadata, identity, checkpoint_hash, checkpoint_source
        )
        for path in files:
            shutil.copy2(path, output / path.name)
        return
    with zipfile.ZipFile(source) as bundle:
        # A Kaggle report has flat files. The batch downloader can also be attached as one ZIP.
        members = bundle.namelist()
        match = "report.json"
        if match not in members:
            matches = []
            for name in members:
                if Path(name).name != "report.json" or "__MACOSX" in Path(name).parts:
                    continue
                metadata = json.loads(bundle.read(name))
                if (metadata.get("stage"), metadata.get("run")) == (identity["stage"], identity["run"]):
                    matches.append(name)
            if len(matches) != 1:
                raise ValueError("No unique matching run in the report ZIP.")
            match = matches[0]
        prefix = match.removesuffix("report.json")
        selected = [
            (Path(name).name, name)
            for name in members
            if name.startswith(prefix)
            and "/" not in name[len(prefix) :]
            and Path(name).suffix in {".json", ".csv", ".png", ".npz"}
            and not Path(name).name.startswith(".")
        ]
        metadata = json.loads(bundle.read(match))
        eval_validate_report(
            [name for name, _ in selected], metadata, identity, checkpoint_hash, checkpoint_source
        )
        for name, member in selected:
            with bundle.open(member) as stream, (output / name).open("wb") as target:
                shutil.copyfileobj(stream, target)


class ReportStore:
    def __init__(self, ctx):
        self.ctx = ctx

    def eval_mounted_id(self, path):
        parts = path.relative_to(self.ctx.input_dir).parts
        return "/".join(parts[1:3]).lower() if len(parts) >= 4 and parts[0] == "datasets" else ""

    def eval_archive_paths(self, dataset_slug):
        return self.ctx.root / "results/evaluation/.saved" / dataset_slug / EVAL_ARCHIVE

    def eval_report_identity(self, run_id, split, config=None, history=None):
        return {
            "schema": EVAL_SCHEMA,
            "stage": self.ctx.settings.stage,
            "run": run_id,
            "tag": self.ctx.settings.run_tag,
            "batch_size": EVAL_BATCH_SIZE,
            "split": eval_json_hash(split),
            "config": config,
            "history": history,
        }

    def eval_restore_report(
        self, run_id, checkpoint_slug, output, identity, checkpoint_hash, checkpoint_source=""
    ):
        if self.ctx.settings.eval_mode == "fresh":
            return False

        slug = eval_result_slug(checkpoint_slug)
        local = self.eval_archive_paths(slug)
        requested = self.ctx.settings.eval_result_sources.get(run_id, "")
        manifest_url = self.ctx.artifacts.manifest_artifact("evaluation_results", run_id)
        preferred = artifact_dataset_id(requested or manifest_url) if requested or manifest_url else ""
        attached_slugs = {slug}
        if preferred:
            attached_slugs.add(preferred.split("/")[1])

        def restore(source, description):
            try:
                with tempfile.TemporaryDirectory(prefix="verified-report-") as directory:
                    temp = Path(directory)
                    eval_unpack_report(source, temp, identity, checkpoint_hash, checkpoint_source)
                    for path in temp.iterdir():
                        shutil.copy2(path, output / path.name)
            except (
                OSError,
                EOFError,
                ValueError,
                TypeError,
                AttributeError,
                KeyError,
                zipfile.BadZipFile,
            ) as error:
                print(f"  Saved evaluation skipped ({description}): {error}", flush=True)
                return False
            print(f"  Reused saved validation/test results from {description}", flush=True)
            return True

        denied = []

        def restore_remote(dataset_id):
            try:
                folder = self.ctx.artifacts.fetch_artifact_dataset(
                    dataset_id, EVAL_ARCHIVE, "report.json"
                )
                candidates = [
                    *sorted(folder.rglob(EVAL_ARCHIVE)),
                    *(path.parent for path in sorted(folder.rglob("report.json"))),
                ]
                for source in candidates:
                    if restore(source, f"https://www.kaggle.com/datasets/{dataset_id}"):
                        return True
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                print(f"  Could not fetch saved results for {dataset_id}: {error}", flush=True)
                if isinstance(error, PermissionError) or re.search(
                    r"\b(?:401|403)\b|\b(?:forbidden|unauthorized)\b", str(error), re.IGNORECASE
                ):
                    denied.append(dataset_id)
            return False

        if not requested and local.is_file() and restore(local, str(local)):
            return True
        if preferred and restore_remote(preferred):
            return True

        archives = sorted(self.ctx.input_dir.rglob(EVAL_ARCHIVE))
        for archive in archives:
            mounted_id = self.eval_mounted_id(archive)
            if requested and mounted_id != preferred:
                continue
            if not requested and not (
                attached_slugs.intersection(archive.parts[:-1])
                or not mounted_id
                or run_id in archive.parts[:-1]
            ):
                # A ZIP containing multiple runs may have an arbitrary Kaggle input name.
                try:
                    with zipfile.ZipFile(archive) as bundle:
                        if "report.json" in bundle.namelist():
                            continue
                except (OSError, zipfile.BadZipFile):
                    continue
            if restore(archive, str(archive)):
                return True

        for meta in sorted(self.ctx.input_dir.rglob("report.json")):
            if requested and self.eval_mounted_id(meta) != preferred:
                continue
            try:
                saved = json.loads(meta.read_text())
                if (saved.get("run"), saved.get("stage")) != (run_id, self.ctx.settings.stage):
                    continue
            except (OSError, ValueError, AttributeError):
                continue
            if restore(meta.parent, str(meta.parent)):
                return True

        if not preferred:
            owners = dict.fromkeys(
                filter(
                    None,
                    (
                        self.ctx.settings.kaggle_username.strip().lower(),
                        checkpoint_source.partition("/")[0],
                    ),
                )
            )
            for owner in owners:
                if restore_remote(f"{owner}/{slug}"):
                    return True
        if denied:
            raise PermissionError(
                f"Saved results access denied for {', '.join(denied)}. "
                'Attach the saved report or use EVAL_MODE="fresh" to score a completed checkpoint.'
            )
        return False

    def eval_save_report(self, checkpoint_slug, output, identity, checkpoint_hash, checkpoint_source):
        slug = eval_result_slug(checkpoint_slug)
        archive = self.eval_archive_paths(slug)
        archive.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            **identity,
            "checkpoint_sha256": checkpoint_hash,
            "checkpoint_dataset": checkpoint_source,
            "threshold_policy": "95th percentile of normal validation scores",
            "test_policy": "Held-out split; flag scores at or above the validation cutoff",
        }
        (output / "report.json").write_text(json.dumps(metadata, indent=2))
        with tempfile.TemporaryDirectory(prefix="eval-publish-", dir=archive.parent) as directory:
            stage = Path(directory)
            staged_archive = stage / EVAL_ARCHIVE
            with zipfile.ZipFile(staged_archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
                for path in sorted(output.iterdir()):
                    if path.is_file():
                        bundle.write(path, path.name)
            os.replace(staged_archive, archive)
            if not self.ctx.settings.publish_eval_results:
                return

            dataset_id = f"{self.ctx.settings.kaggle_username.strip().lower()}/{slug}"
            dataset_url = f"https://www.kaggle.com/datasets/{dataset_id}"
            try:
                shutil.copy2(archive, staged_archive)
                title = (
                    slug.removesuffix("-val-test").replace("-", " ")[:32].rstrip() + " validation test"
                )
                (stage / "dataset-metadata.json").write_text(
                    json.dumps(
                        {
                            "title": title,
                            "id": dataset_id,
                            "licenses": [{"name": "unknown"}],
                        },
                        indent=2,
                    )
                )
                status = eval_kaggle(["status", dataset_id], timeout=60)
                command = (
                    ["version", "-m", "Validation and held-out test results"]
                    if status.returncode == 0
                    else ["create"]
                )
                result = eval_kaggle([*command, "-p", str(stage)], timeout=900)
                if result.returncode:
                    raise RuntimeError((result.stderr or result.stdout).strip()[-800:])
                print(f"  Kaggle accepted report upload: {dataset_url}", flush=True)
            except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                print(
                    f"  Report upload failed for {dataset_id}: {error}. Local archive: {archive}",
                    flush=True,
                )
