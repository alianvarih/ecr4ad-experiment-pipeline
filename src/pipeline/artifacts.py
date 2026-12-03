from pathlib import Path
import os
import pickle
import re
import subprocess
import tempfile
import zipfile
import yaml


def artifact_dataset_id(url):
    value = url.strip().removeprefix("https://www.kaggle.com/datasets/").rstrip("/").lower()
    if not re.fullmatch(r"[a-z0-9_-]+/[a-z0-9-]+", value):
        raise ValueError(f"Expected a Kaggle dataset URL or owner/slug, got {url!r}.")
    return value


def extract_essential_zip(archive, directory):
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            name = Path(member.filename)
            if name.is_absolute() or ".." in name.parts:
                raise ValueError(f"Unsafe archive member {member.filename!r} in {archive.name}.")
        bundle.extractall(directory)


class Artifacts:
    def __init__(self, settings, root, inputs, manifest_path):
        self.settings = settings
        self.cache = root / ".artifact-cache"
        self.inputs = inputs
        self.stage = {1: "bmad", 2: "mnist"}[settings.stage]
        self.manifest = {}
        try:
            manifest_text = manifest_path.read_text()
            manifest = yaml.safe_load(manifest_text)
            if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
                raise ValueError("Expected artifacts.yaml schema_version: 1.")
            for url in manifest.get("essentials", {}).values():
                artifact_dataset_id(url)
            for section in ("checkpoints", "evaluation_results"):
                for stage in ("bmad", "mnist"):
                    for url in manifest.get(section, {}).get(stage, {}).values():
                        artifact_dataset_id(url)
            self.manifest = manifest
            print("Artifact manifest:", manifest_path)
        except (AttributeError, OSError, TypeError, ValueError, yaml.YAMLError) as error:
            print(f"[ARTIFACTS] {error}. Using attached inputs.")

    def manifest_artifact(self, section, run_id):
        # The catalog URLs refer to untagged full runs.
        if self.settings.run_tag or self.settings.smoke_test:
            return ""
        return self.manifest.get(section, {}).get(self.stage, {}).get(run_id, "")

    def artifact_checkpoint_source(self, run_id):
        if self.settings.smoke_test:
            return ""
        return self.settings.checkpoint_sources.get(run_id) or self.manifest_artifact(
            "checkpoints", run_id
        )

    def artifact_path_source(self, path):
        if not path or not path.is_relative_to(self.cache):
            return ""
        parts = path.relative_to(self.cache).parts
        return "/".join(parts[:2]) if len(parts) >= 3 else ""

    def fetch_artifact_dataset(self, url, *required_files):
        dataset_id = artifact_dataset_id(url)
        destination = self.cache / dataset_id
        if destination.is_dir() and any(
            path.is_file() for name in required_files for path in destination.rglob(name)
        ):
            return destination
        destination.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        if (self.settings.auto_backup or self.settings.publish_eval_results) and not env.get("KAGGLE_API_TOKEN"):
            try:
                from kaggle_secrets import UserSecretsClient

                token = UserSecretsClient().get_secret("KAGGLE_API_TOKEN")
                if token:
                    env["KAGGLE_API_TOKEN"] = token
            except Exception:
                pass  # The CLI can also access public datasets anonymously.
        print(f"[ARTIFACTS] Fetching {dataset_id}", flush=True)
        with tempfile.TemporaryDirectory(prefix="fetch-", dir=destination.parent) as temp:
            staging = Path(temp) / "dataset"
            staging.mkdir()
            result = subprocess.run(
                [
                    "kaggle",
                    "datasets",
                    "download",
                    "-d",
                    dataset_id,
                    "-p",
                    str(staging),
                    "--unzip",
                    "-q",
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=600,
            )
            if result.returncode:
                detail = (result.stderr.strip() or result.stdout.strip()).splitlines()
                raise OSError(detail[-1] if detail else f"Kaggle exited with {result.returncode}.")
            if not any(path.is_file() for name in required_files for path in staging.rglob(name)):
                raise FileNotFoundError(f"{dataset_id} has none of: {', '.join(required_files)}.")
            staging.replace(destination)
        return destination

    def fetch_manifest_checkpoint(self, run_id, validate):
        source = self.artifact_checkpoint_source(run_id)
        if not source:
            return None
        try:
            folder = self.fetch_artifact_dataset(source, "last_checkpoint.pth")
        except (
            OSError,
            RuntimeError,
            ValueError,
            KeyError,
            TypeError,
            EOFError,
            pickle.UnpicklingError,
            subprocess.SubprocessError,
        ) as error:
            print(
                f"[RECOVERY] Could not use {source} for {run_id}: {error}. Checking attached inputs.",
                flush=True,
            )
            return None

        candidates = sorted(path for path in folder.rglob("last_checkpoint.pth") if path.is_file())
        if len(candidates) != 1:
            raise ValueError(f"Expected one last_checkpoint.pth in {folder}, got {len(candidates)}.")
        checkpoint = candidates[0]
        try:
            return checkpoint, validate(checkpoint)
        except (
            ValueError,
            RuntimeError,
            KeyError,
            TypeError,
            EOFError,
            pickle.UnpicklingError,
        ) as error:
            if self.settings.action == "train":
                raise ValueError(
                    f"The downloaded checkpoint for {run_id} is incompatible: {error}"
                ) from error
            print(f"[RECOVERY] Skipping incompatible {source}: {error}")
            return None

    def load_essential(self, key, patterns, load_from):
        """Reuse the dataset cache, then try attached inputs if the manifest source fails."""
        url = self.manifest.get("essentials", {}).get(key)
        if url:
            try:
                folder = self.fetch_artifact_dataset(url, *patterns)
                result = load_from(folder)
                if result is not None:
                    return result
                print(
                    f"[ARTIFACTS] {key}: no usable files in {url}. Checking attached inputs.", flush=True
                )
            except (
                OSError,
                ValueError,
                RuntimeError,
                zipfile.BadZipFile,
                subprocess.SubprocessError,
            ) as error:
                print(
                    f"[ARTIFACTS] Could not use {key} from {url}: {error}. Checking attached inputs.",
                    flush=True,
                )
        return load_from(self.inputs)

    def essential_weights(self, key, patterns, minimum_size=1):
        def locate(folder):
            candidates = sorted(
                {
                    path
                    for pattern in patterns
                    for path in folder.rglob(pattern)
                    if path.is_file() and path.stat().st_size >= minimum_size
                }
            )
            if len(candidates) > 1:
                raise ValueError(f"Multiple files match {key}: {candidates}")
            return candidates[0] if candidates else None

        path = self.load_essential(key, patterns, locate)
        if path is None:
            raise FileNotFoundError(
                f"Could not find {key}. Check access to its YAML dataset or attach "
                f"the pretrained weights ({', '.join(patterns)}) as a Kaggle Input."
            )
        print(f"Pretrained weights: {path}", flush=True)
        return path
