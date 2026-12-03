import re

# Reuse the existing checkpoint when it is part of a comparison.
GROUP_REFERENCES = {
    "e2": {"e1_dinomaly": ("E2a", "Dinomaly-style baseline")},
    "e3": {"full_ecr": ("E3", "Full ECR4AD · frozen/frozen reference")},
    "e4": {"full_ecr": ("E4", "Full ECR4AD · regularizer-free reference")},
    "e5": {"full_ecr": ("E5", "Full ECR4AD · deep reference")},
    "e6": {"full_ecr": ("E6", "Full ECR4AD · CONCH reference")},
}
RUN_ALIASES = {
    "e2a": "e1_dinomaly",
    "e2b": "e2_middle",
    "e2c": "e2_deep",
    "e2d": "full_ecr",
    "e2e": "full_ecr",
    "e2d/e2e": "full_ecr",
    "e1_dinomally": "e1_dinomaly",
    "e3_bottleneck_frozen_decoder_frozen": "full_ecr",
    "e3_bottleneck_trainable_decoder_trainable": "e3_both_trainable",
    "e5_deep": "full_ecr",
}


def select_pipeline_runs(stage, requested, catalog):
    if type(stage) is not int or stage not in (1, 2):
        raise ValueError("Choose integer STAGE 1 or 2.")
    key = requested.strip().lower()
    domain = "mnist" if stage == 2 else "bmad"
    available = {}
    for name, spec in catalog.items():
        if domain in spec:
            arm = spec[domain]
            available[name] = (spec["experiment"], (arm["id"], arm["label"], arm.get("reuse", "")))

    if key == "all":
        return key, [
            (run_id, experiment, label, reuse)
            for experiment, (run_id, label, reuse, *_) in available.values()
        ]
    if key in {"e1", "e2", "e3", "e4", "e5", "e6"}:
        # Include references only for groups with their own runs implemented in this stage.
        if any(experiment.lower().startswith(key) for experiment, _ in available.values()):
            references = GROUP_REFERENCES.get(key, {})
            if stage == 2 and key == "e6":
                references = {"full_ecr": ("E6", "Frozen DINOv2 Small · Full ECR4AD reference")}
            return key, [
                (run_id, *references.get(name, (experiment, label)), reuse)
                for name, (experiment, (run_id, label, reuse, *_)) in available.items()
                if experiment.lower().startswith(key) or name in references
            ]
    else:
        canonical = RUN_ALIASES.get(key, key)
        if stage == 2 and key in {"e6_dinov2", "mnist_e6_dinov2"}:
            canonical = "full_ecr"
        for name, (experiment, (run_id, label, reuse, *_)) in available.items():
            if canonical == name or canonical == run_id:
                return run_id, [(run_id, experiment, label, reuse)]
    options = ", ".join(available)
    raise ValueError(f"{requested!r} is unavailable for Stage {stage}. Available runs: {options}.")


def select(ctx):
    if ctx.settings.action not in {"train", "checkpoint"}:
        raise ValueError("Choose ACTION='train' or 'checkpoint'.")
    if not re.fullmatch(r"[A-Za-z0-9_-]{0,32}", ctx.settings.run_tag):
        raise ValueError("RUN_TAG must contain at most 32 letters, numbers, underscores or hyphens.")
    ctx.selection, ctx.selected_runs = select_pipeline_runs(
        ctx.settings.stage, ctx.settings.pipeline_experiment, ctx.catalog
    )
    ctx.selection_request = (ctx.settings.stage, ctx.settings.pipeline_experiment.strip().lower())

    domain = "mnist" if ctx.settings.stage == 2 else "bmad"
    ctx.variants = {arm["id"]: arm for spec in ctx.catalog.values() if (arm := spec.get(domain))}
    ctx.mnist_conditioned_runs = {
        name for name, arm in ctx.variants.items() if "film_placement" in arm["overrides"]
    }
    ctx.run_labels = {
        run_id: f"{experiment} · {label}" for run_id, experiment, label, _ in ctx.selected_runs
    }
    for run_id, label in ctx.run_labels.items():
        print(f"Selected {run_id} · {label}")
