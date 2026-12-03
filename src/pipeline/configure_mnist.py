import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import re
import shutil
import torch
import yaml
import numpy as np
from src.pipeline.paths import SOURCE


def configure(ctx, experiment):
    label = ctx.run_labels[experiment]
    variant = ctx.variants[experiment]
    slug = (
        experiment.replace("mnist_", "mnist_dinov2_", 1)
        + ("_" + ctx.settings.run_tag if ctx.settings.run_tag else "")
        + ("_smoke" if ctx.settings.smoke_test else "")
    )
    if experiment == "mnist_e6_clip":
        slug = slug.replace("mnist_dinov2_e6_clip", "mnist_clip_e6", 1)
    dataset_slug = "ecr4ad-" + slug.replace("_", "-").lower()
    if len(dataset_slug) > 50:
        dataset_slug = (
            dataset_slug[:41].rstrip("-") + "-" + hashlib.sha256(dataset_slug.encode()).hexdigest()[:8]
        )
    run_dir = ctx.root / "results" / "mnist" / slug
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path = run_dir / "config.yaml"
    source_config = SOURCE / variant["reference"]
    config = yaml.safe_load(source_config.read_text())
    config.pop("crop_size", None)
    total = 2 if ctx.settings.smoke_test else ctx.mnist_total_iters
    split_hash = hashlib.sha256()
    for split in (ctx.mnist_train, ctx.mnist_calibration, ctx.mnist_monitor):
        split_hash.update(np.asarray(split.indices, dtype="<i8").tobytes())
    settings = {
        "dataset": "MNIST",
        "image_size": 224,
        "data_root": str(ctx.mnist_root),
        "save_path": str(run_dir),
        "split_seed": ctx.settings.mnist_split_seed,
        "split_sha256": split_hash.hexdigest(),
        "batch_size": ctx.settings.mnist_batch_size,
        "total_iters": total,
        "eval_period": 2 if ctx.settings.smoke_test else ctx.mnist_eval_period,
    }
    settings.update(variant["overrides"])
    for key, value in settings.items():
        config.setdefault(key, {})["value"] = value
    fingerprint = hashlib.sha256(
        json.dumps(
            {
                key: entry["value"]
                for key, entry in config.items()
                if key not in {"save_path", "data_root"}
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    config["configuration_sha256"] = {"value": fingerprint}

    def mnist_checkpoint_step(path):
        state = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
        if state.get("experiment_id") != slug or state.get("configuration_sha256") != fingerprint:
            raise ValueError(
                f"Checkpoint belongs to a different MNIST configuration: {path}. Use a new RUN_TAG for changed settings."
            )
        step = int(state["iteration"])
        if state.get("total_iters") != total or not 0 <= step <= total:
            raise ValueError(f"Invalid checkpoint iteration or budget: {path}")
        return step

    ctx.mnist_checkpoint_validators[experiment] = mnist_checkpoint_step
    checkpoint = run_dir / "last_checkpoint.pth"
    requested = ctx.settings.checkpoint_sources.get(experiment, "").strip().rstrip("/")
    requested = requested.removeprefix("https://www.kaggle.com/datasets/").lower()
    if requested and not re.fullmatch(r"[^/]+/[^/]+", requested):
        raise ValueError("Use owner/dataset-slug in CHECKPOINT_SOURCES.")
    candidates = []
    remote = None
    if (ctx.settings.action == "train" or ctx.settings.fetch_checkpoints) and (requested or not checkpoint.is_file()):
        remote = ctx.artifacts.fetch_manifest_checkpoint(experiment, mnist_checkpoint_step)
    if remote:
        path, step = remote
        candidates.append((step, path))
    else:
        for path in ctx.input_dir.rglob("last_checkpoint.pth"):
            parts = path.relative_to(ctx.input_dir).parts[:-1]
            if requested:
                if not any(
                    "/".join(parts[index : index + 2]).lower() == requested
                    for index in range(len(parts) - 1)
                ):
                    continue
            elif dataset_slug not in parts:
                continue
            try:
                candidates.append((mnist_checkpoint_step(path), path))
            except (OSError, ValueError, RuntimeError) as error:
                if ctx.settings.action == "train":
                    raise
                print(f"[RECOVERY] Skipped {path}: {error}", flush=True)
    if ctx.settings.action == "train" and requested and not candidates:
        raise FileNotFoundError(f"No usable checkpoint for {experiment} from {requested}.")
    try:
        local_step = mnist_checkpoint_step(checkpoint) if checkpoint.is_file() else -1
    except (OSError, ValueError, RuntimeError) as error:
        if ctx.settings.action == "train":
            raise
        print(f"[RECOVERY] Ignored incompatible working checkpoint: {error}", flush=True)
        local_step = -1
    if candidates:
        best_step = max(step for step, _ in candidates)
        best_sources = [path for step, path in candidates if step == best_step]
        if best_step > local_step and len(best_sources) > 1:
            raise ValueError(
                "Multiple MNIST checkpoints have the latest iteration. Set CHECKPOINT_SOURCES for this run."
            )
        if best_step > local_step:
            mounted = best_sources[0]
            if best_step == total or ctx.settings.action == "checkpoint":
                checkpoint = mounted
            else:
                best = mounted.parent / "best_model.pth"
                if not best.is_file():
                    raise FileNotFoundError(f"Missing best_model.pth beside {mounted}")
                backbone = config["backbone"]["value"]
                destination = run_dir / "weights" / f"MNIST_{backbone}_best_model_patch_train.pth"
                destination.parent.mkdir(exist_ok=True)
                shutil.copy2(best, destination)
                with NamedTemporaryFile(dir=run_dir, delete=False) as stream:
                    staged = Path(stream.name)
                try:
                    shutil.copy2(mounted, staged)
                    staged.replace(checkpoint)
                finally:
                    staged.unlink(missing_ok=True)
            print(f"{label} recovery source at iteration {best_step}: {mounted}")

    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    runner = SOURCE / "src/training/trainer.py"
    train_module = "src.training.trainer"
    print(f"{label} config: {config_path} (reference {source_config.name})")
    return dict(
        EXPERIMENT=experiment,
        MODE="compact",
        CKPT=checkpoint,
        RUN_DIR=run_dir,
        CONFIG_PATH=config_path,
        runner=runner,
        TOTAL=total,
        slug=slug,
        TRAIN_MODULE=train_module,
        is_e6=False,
        LEGACY=None,
        compact_dataset=dataset_slug,
    )
