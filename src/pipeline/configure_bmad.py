import hashlib
import json
from pathlib import Path
import re
import shutil
import torch
import yaml
from src.pipeline.paths import SOURCE


def configure(ctx, EXPERIMENT):
    variant = ctx.variants[EXPERIMENT]
    is_e6 = EXPERIMENT == "e6_dinov2"
    author_yaml = {"e1_dinomaly_8l": "ablation1", "e2_middle_8l": "ablation2"}.get(EXPERIMENT)
    legacy_info = {
        "full_ecr": {"dataset": "ecr4ad-training-checkpoint", "directory": "bmad_full_gpu"},
        "no_ecr": {"dataset": "ecr4ad-bmad-no-ecr-checkpoint", "directory": "bmad_no_ecr"},
    }
    slug = (
        ("dinov2_" if is_e6 else "conch_")
        + EXPERIMENT
        + ("_" + ctx.settings.run_tag if ctx.settings.run_tag else "")
        + ("_smoke" if ctx.settings.smoke_test else "")
    )
    COMPACT_DIR = ctx.root / "results/bmad_compact" / slug
    original_dataset_slug = "ecr4ad-bmad-compact-" + slug.replace("_", "-")
    short_names = {
        "e3_bottleneck_frozen_decoder_trainable": "ecr4ad-bmad-e3-bf-dt",
        "e3_bottleneck_trainable_decoder_frozen": "ecr4ad-bmad-e3-bt-df",
    }
    compact_dataset = original_dataset_slug
    if EXPERIMENT in short_names and not ctx.settings.run_tag and not ctx.settings.smoke_test:
        compact_dataset = short_names[EXPERIMENT]
    elif len(compact_dataset) > 50:
        suffix = hashlib.sha256(original_dataset_slug.encode()).hexdigest()[:16]
        compact_dataset = f"{original_dataset_slug[:33].rstrip('-')}-{suffix}"
    LEGACY = (
        legacy_info.get(EXPERIMENT) if not ctx.settings.smoke_test and not ctx.settings.run_tag else None
    )
    # Use the manifest and attached datasets for recovery. KAGGLE_USERNAME controls publication.
    # Optional team settings for this run.
    CHECKPOINT_SOURCE = ctx.settings.checkpoint_sources.get(
        EXPERIMENT, ""
    )  # Optional Kaggle dataset URL or owner/slug
    requested_source = (
        CHECKPOINT_SOURCE.strip().lower().removeprefix("https://www.kaggle.com/datasets/").rstrip("/")
    )
    if requested_source and not re.fullmatch(r"[a-z0-9_-]+/[a-z0-9_-]+", requested_source):
        raise ValueError("Set CHECKPOINT_SOURCE to owner/dataset-slug or leave it empty.")

    def matching_checkpoints(*dataset_slugs):
        matches = []
        for path in sorted(ctx.input_dir.rglob("last_checkpoint.pth")):
            parts = path.relative_to(ctx.input_dir).parts[:-1]
            for position, part in enumerate(parts):
                if part not in dataset_slugs:
                    continue
                if requested_source and (
                    position == 0
                    or "/".join(parts[position - 1 : position + 1]).lower() != requested_source
                ):
                    continue
                matches.append(path)
                break
        return matches

    legacy_local = ctx.root / "results" / LEGACY["directory"] / "last_checkpoint.pth" if LEGACY else None
    compact_local = COMPACT_DIR / "last_checkpoint.pth"
    legacy_slugs = [LEGACY["dataset"]] if LEGACY else []
    if LEGACY and EXPERIMENT == "full_ecr":
        legacy_slugs.append("ecr4ad-bmad-checkpoint-first")

    def saved_step(path, total, mode):
        state = torch.load(path, map_location="cpu", weights_only=False)
        if mode == "compact" and state.get("experiment_id") != slug:
            raise ValueError(f"Experiment mismatch in {path}")
        if mode == "legacy":
            model_keys = state.get("model", {}).keys()
            required = {"bottleneck.0.fc1.weight", "decoder.0.attn.qkv.weight"}
            if EXPERIMENT == "full_ecr":
                required.update(
                    {
                        "visual_encoder.trunk.patch_embed.proj.weight",
                        "film_in.mlp.0.weight",
                        "film_dec.0.mlp.0.weight",
                    }
                )
                wrong_encoder = "encoder.patch_embed.proj.weight" in model_keys
            else:
                required.add("encoder.patch_embed.proj.weight")
                wrong_encoder = any(
                    key.startswith(("visual_encoder.", "film_in.", "film_dec.")) for key in model_keys
                )
            if (
                state.get("experiment_id") not in (None, slug)
                or wrong_encoder
                or not required <= model_keys
            ):
                raise ValueError(f"Expected a {EXPERIMENT} training checkpoint in {path}")
            if int(state["iteration"]) < total and ctx.settings.action == "train":
                resume_keys = {
                    "optimizer",
                    "scheduler",
                    "next_epoch",
                    "max_auroc",
                    "torch_rng",
                    "numpy_rng",
                    "python_rng",
                    "cuda_rng",
                }
                if not resume_keys <= state.keys():
                    raise ValueError(f"Missing training state needed to resume {path}")
        step = int(state["iteration"])
        if int(state["total_iters"]) != total or not 0 <= step <= total:
            raise ValueError(f"Training budget or iteration mismatch in {path}")
        return step

    def checkpoint_mode(path):
        source_slug = ctx.artifacts.artifact_path_source(path).partition("/")[2]
        return "legacy" if source_slug in legacy_slugs else "compact"

    budget = 2 if ctx.settings.smoke_test else 15900
    local_exists = compact_local.is_file() or bool(legacy_local and legacy_local.is_file())
    remote = None
    if (ctx.settings.action == "train" or ctx.settings.fetch_checkpoints) and (requested_source or not local_exists):
        remote = ctx.artifacts.fetch_manifest_checkpoint(
            EXPERIMENT, lambda path: saved_step(path, budget, checkpoint_mode(path))
        )
    if remote:
        remote_checkpoint, _ = remote
        is_legacy = checkpoint_mode(remote_checkpoint) == "legacy"
        legacy_mounts = [remote_checkpoint] if is_legacy else []
        compact_mounts = [] if is_legacy else [remote_checkpoint]
    else:
        legacy_mounts = matching_checkpoints(*legacy_slugs)
        compact_mounts = matching_checkpoints(compact_dataset, original_dataset_slug)
    if ctx.settings.action == "train" and requested_source and not (legacy_mounts or compact_mounts):
        raise FileNotFoundError(f"No usable checkpoint for {EXPERIMENT} from {requested_source}.")
    legacy_available = bool(LEGACY and (legacy_local.is_file() or legacy_mounts))
    compact_available = compact_local.is_file() or bool(compact_mounts)
    if requested_source:
        # An explicit attached source selects the checkpoint format even if both formats are present locally.
        legacy_available = bool(legacy_mounts)
        compact_available = bool(compact_mounts)
    if not (legacy_available or compact_available):
        print(f"No training checkpoint found for {slug}. Section 5 starts at iteration 0 in train mode.")
    if legacy_available and compact_available:
        raise RuntimeError(
            "Both legacy and compact checkpoints exist for the same experiment; choose explicitly before proceeding."
        )
    MODE = "legacy" if legacy_available else "compact"

    candidates = legacy_mounts if MODE == "legacy" else compact_mounts
    local_checkpoint = legacy_local if MODE == "legacy" else compact_local
    mounted_checkpoint = None
    if candidates:
        if remote:
            path, step = remote
            steps = [(step, path)]
        else:
            steps = [(saved_step(path, budget, MODE), path) for path in candidates]
        newest = max(step for step, _ in steps)
        winners = [path for step, path in steps if step == newest]
        if len(winners) > 1:

            def digest(path):
                with path.open("rb") as stream:
                    return hashlib.file_digest(stream, "sha256").digest()

            if len({digest(path) for path in winners}) > 1:
                raise ValueError(
                    f"Different checkpoints at step {newest} for {EXPERIMENT}. "
                    f"Set CHECKPOINT_SOURCES[{EXPERIMENT!r}] in Section 1: {winners}"
                )
        mounted_checkpoint = winners[0]

    def restore_attached(total):
        if mounted_checkpoint is None:
            return
        remote_step = saved_step(mounted_checkpoint, total, MODE)
        local_step = saved_step(local_checkpoint, total, MODE) if local_checkpoint.is_file() else -1
        print(f"Recovery checkpoint at iteration {remote_step}: {mounted_checkpoint}")
        if remote_step > local_step:
            from tempfile import NamedTemporaryFile

            with NamedTemporaryFile(dir=local_checkpoint.parent, delete=False) as tmp:
                staging = Path(tmp.name)
            try:
                shutil.copy2(mounted_checkpoint, staging)
                if author_yaml:
                    # Preserve the best weights accumulated before this teammate handoff.
                    best = mounted_checkpoint.parent / "best_model.pth"
                    if best.is_file():
                        dest = RUN_DIR / "weights/Camelyon16BMAD_conch_best_model_patch_train.pth"
                        dest.parent.mkdir(exist_ok=True)
                        shutil.copy2(best, dest)
                    elif remote_step >= cfg["eval_period"]["value"]:
                        raise FileNotFoundError(f"Missing best_model.pth beside {mounted_checkpoint}")
                staging.replace(local_checkpoint)
            finally:
                staging.unlink(missing_ok=True)

    RUN_DIR = ctx.root / "results" / LEGACY["directory"] if MODE == "legacy" else COMPACT_DIR
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    CKPT = RUN_DIR / "last_checkpoint.pth"
    CONFIG_PATH = RUN_DIR / "config.yaml"
    base = SOURCE / variant["reference"]
    cfg = yaml.safe_load(base.read_text())
    if author_yaml:
        expected = {
            "target_layers": list(range(2, 10)),
            "fuse_layers": [[0, 1, 2, 3], [4, 5, 6, 7]],
            "enable_ecr": False,
            "feature_jitter": False,
            "save_best": True,
            "attn_method": "linear_attn" if author_yaml == "ablation1" else "qkv_attn",
            "bottleneck_dropout": 0.2 if author_yaml == "ablation1" else 0.0,
        }
        for key, value in expected.items():
            if cfg[key]["value"] != value:
                raise ValueError(f"Unexpected {key} in {base}")

    for key, val in {
        "dataset": "Camelyon16BMAD",
        "backbone": "dinov2reg_vit_small_14" if is_e6 else "conch",
        "batch_size": 2 if ctx.settings.smoke_test else 32,
        "total_iters": 2 if ctx.settings.smoke_test else 15900,
        "eval_period": (
            2 if ctx.settings.smoke_test else (cfg["eval_period"]["value"] if author_yaml else 500)
        ),
        "save_path": str(RUN_DIR),
        "data_root": str(ctx.bmad),
        **variant["overrides"],
    }.items():
        cfg.setdefault(key, {})["value"] = val
    if MODE == "compact":
        config_settings = {k: v["value"] for k, v in cfg.items() if k not in ("save_path", "data_root")}
        fingerprint = hashlib.sha256(json.dumps(config_settings, sort_keys=True).encode()).hexdigest()
        manifest = RUN_DIR / "experiment_manifest.json"
        if manifest.exists():
            if json.loads(manifest.read_text())["configuration_sha256"] != fingerprint:
                raise ValueError("This run folder already has different settings. Choose a new run tag.")
        else:
            manifest.write_text(
                json.dumps(
                    {
                        "experiment": EXPERIMENT,
                        "configuration_sha256": fingerprint,
                        "settings": config_settings,
                    },
                    indent=2,
                )
            )
    CONFIG_PATH.write_text(yaml.safe_dump(cfg, sort_keys=False))
    runner = SOURCE / "src/training/trainer.py"
    TRAIN_MODULE = "src.training.trainer"
    # Always trust the checkpoint's saved progress, never a fixed iteration.
    TOTAL = int(cfg["total_iters"]["value"])
    local_step = saved_step(CKPT, TOTAL, MODE) if CKPT.is_file() else -1
    if (
        mounted_checkpoint
        and newest > local_step
        and (newest == TOTAL or ctx.settings.action == "checkpoint")
    ):
        CKPT = mounted_checkpoint
    elif ctx.settings.action == "train":
        restore_attached(TOTAL)
    INITIAL_ITERATION = saved_step(CKPT, TOTAL, MODE) if CKPT.is_file() else 0
    COMPLETE = INITIAL_ITERATION >= TOTAL
    print("Experiment:", EXPERIMENT, "| trainer:", MODE, "| ECR:", cfg["enable_ecr"]["value"])
    print("Checkpoint:", CKPT)
    print("Progress:", f"{INITIAL_ITERATION}/{TOTAL}", "| already complete:", COMPLETE)
    print("Module:", TRAIN_MODULE)

    return dict(
        EXPERIMENT=EXPERIMENT,
        MODE=MODE,
        CKPT=CKPT,
        RUN_DIR=RUN_DIR,
        CONFIG_PATH=CONFIG_PATH,
        runner=runner,
        TOTAL=TOTAL,
        slug=slug,
        TRAIN_MODULE=TRAIN_MODULE,
        is_e6=is_e6,
        LEGACY=LEGACY,
        compact_dataset=compact_dataset,
    )
