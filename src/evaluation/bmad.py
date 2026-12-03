from src.evaluation.bmad_plots import eval_draw_distributions, eval_draw_history
from src.evaluation.bmad_models import eval_build_model, eval_audit_e3_optimizer
from src.pipeline.catalog import select_pipeline_runs
from functools import partial
import yaml
from src.pipeline.paths import SOURCE
from src.evaluation.metrics import f1_score_max
from src.evaluation import review, reports, scoring
from src.evaluation.device import select_eval_device, fresh_eval_blocker
from src.evaluation.paper import EVAL_PAPER_URL, eval_paper_reference, eval_paper_metric_cols


def evaluate(ctx):
    # Section 6 — Evaluate the BMAD runs selected in Section 1.
    # Optional CSV with tile,group,artifact_type. Tile paths are relative to the BMAD data root.
    # A CSV overrides the built-in examples. Accepted groups: artifact, metastatic, normal.
    # artifact_type is optional and can describe the severity or appearance.
    EVAL_ARTIFACT_REVIEW_CSV = ""
    EVAL_REVIEW_EXAMPLES = yaml.safe_load((SOURCE / "configs/tissue_review.yaml").read_text())
    # Optional mapping of internal run IDs to a CSV or a list of CSVs for resumed training.
    # CSV columns: iteration,val_auroc or epoch,val_auroc. Use actual cumulative steps.
    # A validation_history.csv beside the selected checkpoint is detected automatically.
    EVAL_VALIDATION_HISTORIES = {}

    # Optional exact trusted checkpoint paths, keyed by the internal experiment ID.
    # Use this for tagged runs or to choose between different teammates' completed runs.
    if ctx.settings.smoke_test:
        raise ValueError(
            "Smoke checkpoints are isolated. Set SMOKE_TEST=False and rerun Section 1 for full evaluation."
        )
    EVAL_CHECKPOINTS = {}

    EVAL_VERBOSE_ERRORS = False
    # Read mounted checkpoints sequentially to temporary local disk before loading tensors.

    import hashlib
    import json
    import pickle
    import shutil
    import tempfile
    import traceback
    from contextlib import contextmanager
    from urllib.parse import quote
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import torch
    from IPython.display import display
    from PIL import Image
    from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
    from torch.utils.data import Subset

    eval_project, eval_input, eval_data = ctx.root, ctx.input_dir, ctx.bmad
    if not (eval_data / "test/good/img").is_dir():
        data_candidates = [
            path
            for path in eval_input.rglob("camelyon16_256")
            if (path / "test/good/img").is_dir() and (path / "valid/good/img").is_dir()
        ]
        if len(data_candidates) != 1:
            raise FileNotFoundError(
                "Prepare the BMAD images in Section 3, or attach one extracted BMAD dataset."
            )
        eval_data = data_candidates[0]

    from dataloader.camelyon16_bmad import Camelyon16BMAD

    eval_selection, eval_experiments = ctx.selection, ctx.selected_runs
    print("Selected runs:", ", ".join(name for name, *_ in eval_experiments), flush=True)
    eval_metrics = ["AUROC", "AP", "F1-max", "TPR", "FPR"]
    eval_metrics = ["AUROC", "AP", "F1-max", "TPR", "FPR"]

    eval_legacy = {
        "full_ecr": ("bmad_full_gpu", ("ecr4ad-training-checkpoint", "ecr4ad-bmad-checkpoint-first")),
        "no_ecr": ("bmad_no_ecr", ("ecr4ad-bmad-no-ecr-checkpoint",)),
    }
    eval_short_slugs = {
        "e3_bottleneck_frozen_decoder_trainable": "ecr4ad-bmad-e3-bf-dt",
        "e3_bottleneck_trainable_decoder_frozen": "ecr4ad-bmad-e3-bt-df",
    }
    eval_device = select_eval_device(ctx.settings.eval_device)
    eval_score = partial(scoring.eval_score, eval_device=eval_device)
    eval_local_checkpoint = partial(scoring.eval_local_checkpoint, eval_input=ctx.input_dir)
    store = reports.ReportStore(ctx)
    eval_folder = "all_bmad" if eval_selection == "all" else f"bmad_{eval_selection}"
    if any(row[0] in {"e1_dinomaly_8l", "e2_middle_8l"} for row in ctx.selected_runs):
        eval_folder += "_8l"
    if ctx.settings.run_tag:
        eval_folder += "_" + ctx.settings.run_tag
    eval_output = eval_project / "results/evaluation" / eval_folder
    eval_output.mkdir(parents=True, exist_ok=True)
    eval_attached = sorted(eval_input.rglob("last_checkpoint.pth"))

    @contextmanager
    def eval_stage(label):
        try:
            yield
        except Exception as error:
            raise RuntimeError(f"{label}: {type(error).__name__}: {error}") from error

    def eval_checkpoint_origin(path):
        remote = ctx.artifacts.artifact_path_source(path)
        if remote:
            return remote, f"https://www.kaggle.com/datasets/{remote}"
        try:
            parts = path.relative_to(eval_input).parts
        except ValueError:
            return "Local working checkpoint", ""
        # Standard Kaggle mount: /kaggle/input/datasets/<owner>/<slug>/...
        if len(parts) >= 4 and parts[0] == "datasets":
            owner, slug = parts[1:3]
            return f"{owner}/{slug}", f"https://www.kaggle.com/datasets/{quote(owner)}/{quote(slug)}"
        # Older mounts expose only the dataset slug.
        return parts[0], ""

    def eval_candidates(name):
        prefix = "dinov2_" if name == "e6_dinov2" else "conch_"
        run_id = prefix + name + ("_" + ctx.settings.run_tag if ctx.settings.run_tag else "")
        remote = "ecr4ad-bmad-compact-" + run_id.replace("_", "-")
        short = eval_short_slugs.get(name, remote) if not ctx.settings.run_tag else remote
        if len(short) > 50:
            short = f"{remote[:33].rstrip('-')}-{hashlib.sha256(remote.encode()).hexdigest()[:16]}"
        remote_names = {remote, short}
        local = [eval_project / "results/bmad_compact" / run_id / "last_checkpoint.pth"]
        if name in eval_legacy and not ctx.settings.run_tag:
            directory, legacy_slugs = eval_legacy[name]
            local.append(eval_project / "results" / directory / "last_checkpoint.pth")
            remote_names.update(legacy_slugs)
        if name in EVAL_CHECKPOINTS:
            return run_id, [Path(EVAL_CHECKPOINTS[name])]
        attached = [
            path
            for path in eval_attached
            if remote_names.intersection(path.relative_to(eval_input).parts[:-1])
        ]
        source = (
            ctx.settings.checkpoint_sources.get(name, "")
            .lower()
            .removeprefix("https://www.kaggle.com/datasets/")
            .rstrip("/")
        )
        if source:
            attached = [p for p in attached if eval_checkpoint_origin(p)[0].lower() == source]
        return run_id, list(dict.fromkeys(path.resolve() for path in local + attached if path.is_file()))

    def eval_read_checkpoint(path):
        # Load only trusted training checkpoint datasets. mmap avoids paging optimizer tensors into RAM.
        return torch.load(path, map_location="cpu", mmap=True, weights_only=False)

    def eval_select_checkpoint(name, paths=None):
        run_id, discovered = eval_candidates(name)
        paths = discovered if paths is None else paths
        completed, incomplete, rejected = [], [], []
        for path in paths:
            try:
                with eval_stage("Read checkpoint metadata"):
                    state = eval_read_checkpoint(path)
                iteration, total = int(state["iteration"]), int(state["total_iters"])
                saved_id = state.get("experiment_id")
                legacy_id = saved_id in (None, name) and name in eval_legacy
                tagged_id = (
                    name in EVAL_CHECKPOINTS
                    and isinstance(saved_id, str)
                    and saved_id.startswith(run_id + "_")
                )
                if not (saved_id == run_id or legacy_id or tagged_id) or "model" not in state:
                    raise ValueError(f"unexpected checkpoint identity {saved_id!r}")
                if total != 15900 or not 0 <= iteration <= total:
                    raise ValueError(
                        f"expected full-run budget and valid progress, got {iteration}/{total}"
                    )
                if iteration == total:
                    completed.append(path)
                else:
                    incomplete.append(f"{iteration}/{total} at {path}")
            except (
                OSError,
                RuntimeError,
                ValueError,
                KeyError,
                TypeError,
                EOFError,
                pickle.UnpicklingError,
            ) as error:
                rejected.append(f"{path}: {type(error).__name__}: {error}")
        if not completed:
            return None, "; ".join(incomplete + rejected) or "No attached or local checkpoint found"
        if len(completed) > 1:
            print("  Comparing copies of the completed checkpoint.", flush=True)
            digests = set()
            for path in completed:
                with eval_stage(f"Compare duplicate checkpoint bytes ({path})"):
                    digests.add(reports.eval_file_hash(path))
                if len(digests) > 1:
                    return (
                        None,
                        "Multiple different completed checkpoints; choose one in EVAL_CHECKPOINTS: "
                        + ", ".join(map(str, completed)),
                    )
        # Prefer the attached copy on a tie so its paired training YAML is used.
        chosen = next((path for path in completed if path.is_relative_to(eval_input)), completed[0])
        return chosen, ""

    def eval_load_config(name, path):
        files = [path.parent / "config.yaml"]
        if name in eval_legacy:
            files.append(
                path.parent
                / (
                    "conch_bmad_config_full_gpu.yaml"
                    if name == "full_ecr"
                    else "conch_bmad_config_no_ecr.yaml"
                )
            )
        for file in files:
            if file.is_file():
                return {
                    key: entry["value"] for key, entry in yaml.safe_load(file.read_text()).items()
                }, str(file)
        if name not in eval_legacy:
            raise FileNotFoundError("Keep the checkpoint beside its saved config.yaml.")
        # Architecture settings documented for the historical Full ECR4AD and No-ECR runs.
        return {
            "dataset": "Camelyon16BMAD",
            "backbone": "conch",
            "image_size": 224,
            "total_iters": 15900,
            "enable_ecr": name == "full_ecr",
            "target_layers": [8, 9, 10, 11],
            "fuse_layers": [[0], [1], [2], [3]],
            "bottleneck_dropout": 0.0,
            "feature_jitter": False,
            "attn_method": "qkv_attn",
            "num_heads": 1,
            "mask_neighbor_size": 0,
            "remove_class_token": False,
            "bottleneck_fusion": True,
        }, "Historical Full ECR4AD / No-ECR settings (saved YAML unavailable)"

    def eval_review_tiles_file(path, test_root, test_tiles):
        columns = ["tile", "group", "artifact_type"]
        review = (
            pd.read_csv(path, dtype=str, keep_default_na=False)
            if path
            else pd.DataFrame(EVAL_REVIEW_EXAMPLES, columns=columns)
        )
        if not {"tile", "group"} <= set(review):
            raise ValueError("Expected tile and group columns in the artifact review CSV.")
        if "artifact_type" not in review:
            review["artifact_type"] = ""
        review = review[["tile", "group", "artifact_type"]].copy()
        review["group"] = review["group"].str.strip().str.lower()
        if not review["group"].isin(["artifact", "metastatic", "normal"]).all():
            raise ValueError("Use artifact, metastatic, or normal in the group column.")
        review["tile"] = review["tile"].map(lambda tile: str(test_root / tile.strip()))
        if review["tile"].duplicated().any() or not review["tile"].isin(test_tiles).all():
            raise ValueError(
                "Provide unique held-out paths relative to the BMAD data root, such as test/good/img/0.png."
            )
        return review

    def eval_final_grids(rows):
        from IPython.display import Markdown

        available = {
            row["Run ID"]: row
            for row in rows
            if row["Run ID"] in review_panels and review_panels[row["Run ID"]]["maps"]
        }
        if not available:
            return

        def model(name, variant):
            return variant, float(available[name]["Threshold"]), review_panels[name]

        review.show_review_heading()
        outcomes = [model(name, row["Variant"]) for name, row in available.items()]
        for start in range(0, len(outcomes), 4):
            review.draw_review_outcomes(
                outcomes[start : start + 4], eval_output / f"outcomes_comparison_{start // 4 + 1}.png"
            )

        review.show_review_heading("BMAD tissue and imaging artifact review")
        if eval_selection == "all":
            for group in ("E2", "E3", "E4", "E5", "E6"):
                _, group_runs = select_pipeline_runs(1, group, ctx.catalog)
                models = [
                    model(run_id, variant)
                    for run_id, _, variant, _ in group_runs
                    if run_id in available and review_panels[run_id]["artifacts"]
                ]
                if not models:
                    continue
                display(Markdown(f"#### {group}" + (" · includes E1 as E2a" if group == "E2" else "")))
                review.draw_review_artifacts(models, eval_output / f"artifacts_{group.lower()}.png")
        else:
            review.draw_review_artifacts(outcomes, eval_output / "artifacts_comparison_1.png")

    def eval_case_review(name, model, test, scores, threshold, output):
        cases = scoring.eval_case_examples(scores)
        examples = [
            (
                f"{code} · {title}\nn={cases[code][0]}",
                None if row is None else row["tile"],
                None if row is None else row["anomaly_score"],
            )
            for code, title, _, _ in scoring.EVAL_CASES
            for row in [cases[code][1]]
        ]
        review = eval_review_tiles.merge(scores, on="tile", validate="one_to_one")
        # Keep the six reviewed artifact tiles and both clean controls in the figure.
        # For a custom CSV, summarize every row and show up to eight examples per group.
        display_review = review.groupby("group", sort=False).head(8)
        extra_tiles = {tile for _, tile, _ in examples if tile} | set(display_review["tile"])
        indices = [index for index, tile in enumerate(test.data) if tile in extra_tiles]
        _, maps = eval_score(model, Subset(test, indices), extra_tiles, split="Review tiles")
        diagnostics = []
        for tile, error in maps.items():
            pixels = error.ravel()
            k = max(1, int(len(pixels) * 0.01))
            reconstructed = np.partition(pixels, len(pixels) - k)[-k:].mean()
            stored = scores.loc[scores["tile"] == tile, "anomaly_score"].item()
            diagnostics.append(
                {
                    "tile": tile,
                    "map_min": pixels.min(),
                    "map_max": pixels.max(),
                    "map_std": pixels.std(),
                    "score_from_map": reconstructed,
                    "test_score": stored,
                }
            )
            if pixels.std() < 1e-7 or not np.isclose(reconstructed, stored, rtol=0.001, atol=1e-5):
                print(
                    f"Review map for {tile}: spatial SD {pixels.std():.6g}, map score {reconstructed:.6g}, test score {stored:.6g}"
                )
        pd.DataFrame(diagnostics).to_csv(output / f"{name}_map_checks.csv", index=False)
        images = {}
        for tile in maps:
            with Image.open(tile) as image:
                images[tile] = np.asarray(image.convert("RGB"))
        review_panels[name] = {"outcomes": examples, "artifacts": [], "maps": maps, "images": images}
        pd.DataFrame(
            [
                {
                    "outcome": code,
                    "count": count,
                    "tile": row["tile"] if row is not None else "",
                    "anomaly_score": row["anomaly_score"] if row is not None else None,
                }
                for code, (count, row) in cases.items()
            ]
        ).to_csv(output / f"{name}_outcomes.csv", index=False)
        if not review.empty:
            review.to_csv(output / f"{name}_artifact_review.csv", index=False)
            report = review.assign(split_label=review["label"].map({0: "Good", 1: "Ungood"})).copy()
            report["Prediction"] = report["predicted_abnormal"].map({True: "Abnormal", False: "Normal"})

            panels = []
            for row in display_review.itertuples():
                split = "Good" if row.label == 0 else "Ungood"
                category = (
                    f"{row.artifact_type} artifact".strip()
                    if row.group == "artifact"
                    else f"{row.group.capitalize()} without artifact"
                )
                decision = "Flagged" if row.predicted_abnormal else "Passed"
                title = f"{split} #{Path(row.tile).stem} · {category}\n{decision}"
                panels.append((title, row.tile, row.anomaly_score))
            review_panels[name]["artifacts"] = panels

    def eval_history_sources(name, checkpoint):
        sources = EVAL_VALIDATION_HISTORIES.get(name)
        if sources is None:
            source = checkpoint.parent / "validation_history.csv" if checkpoint else None
            return [source] if source and source.is_file() else []
        return [sources] if isinstance(sources, (str, Path)) else list(sources)

    def eval_one(name, checkpoint, val, test, output, cfg, config_source):
        print("  Preparing checkpoint weights.", flush=True)
        with eval_stage("Build model on CPU"):
            model = eval_build_model(name, cfg)
        with eval_stage("Read checkpoint weights"), eval_local_checkpoint(checkpoint) as local:
            state = eval_read_checkpoint(local)
            model.load_state_dict(state["model"], strict=True)
            audit = ""
            if name.startswith("e3_"):
                try:
                    audit = eval_audit_e3_optimizer(name, cfg, model, state)
                except (KeyError, TypeError, ValueError) as error:
                    audit = f"Unverified: {error}"
                    print(f"  FiLM audit: {audit}", flush=True)
            optimizer = state.get("optimizer", {})
            ids = {i for group in optimizer.get("param_groups", []) for i in group["params"]}
            moments = [optimizer.get("state", {}).get(i, {}).get("exp_avg") for i in ids]
            trainable = (
                sum(m.numel() for m in moments)
                if moments and all(m is not None for m in moments)
                else None
            )
            del optimizer, moments, state
        with eval_stage(f"Move model to {eval_device}"):
            model = model.to(eval_device).eval()
        try:
            profiles[name] = scoring.eval_profile(model, eval_device, test, trainable)
        except Exception as error:
            profiles[name] = {
                "Total parameters": sum(p.numel() for p in model.parameters()),
                "Optimizer parameters": trainable,
                "Profile issue": str(error),
            }
        with eval_stage("Calibrate threshold on normal validation tiles"):
            val_scores, _ = eval_score(model, val, split="Validation")
            threshold = float(np.percentile(val_scores["anomaly_score"], 95))
        val_scores.assign(
            tile_relative=[str(Path(tile).relative_to(eval_data)) for tile in val_scores["tile"]]
        ).to_csv(output / "calibration_scores.csv", index=False)
        with eval_stage("Score held-out test tiles"):
            scores, _ = eval_score(model, test, split="Test")
        y, pred = scores["label"], scores["anomaly_score"]
        positive = pred >= threshold
        scores["predicted_abnormal"] = positive
        scores.insert(
            1, "tile_relative", [str(Path(tile).relative_to(eval_data)) for tile in scores["tile"]]
        )
        scores.to_csv(output / f"{name}_test_scores.csv", index=False)
        try:
            eval_case_review(name, model, test, scores, threshold, output)
        except Exception as error:
            print(
                f"  Outcome/artifact review failed for {name}: {type(error).__name__}: {error}",
                flush=True,
            )
            if EVAL_VERBOSE_ERRORS:
                print(traceback.format_exc(), flush=True)
        return {
            "Experiment": name,
            "AUROC": roc_auc_score(y, pred),
            "AP": average_precision_score(y, pred),
            "F1-max": f1_score_max(y, pred),
            "TPR": positive[y == 1].mean(),
            "FPR": positive[y == 0].mean(),
            "Threshold": threshold,
            "Test tiles": len(scores),
            "Weights": "Final checkpoint",
            "Checkpoint": str(checkpoint),
            "Config": config_source,
            "E3 audit": audit,
        }, scores

    eval_val = Camelyon16BMAD(str(eval_data), setname="valid", image_size=224)
    eval_test = Camelyon16BMAD(str(eval_data), setname="test", image_size=224)
    val_counts = tuple(eval_val.label.count(label) for label in (0, 1))
    test_counts = tuple(eval_test.label.count(label) for label in (0, 1))
    try:
        eval_review_tiles = eval_review_tiles_file(EVAL_ARTIFACT_REVIEW_CSV, eval_data, eval_test.data)
    except (OSError, ValueError) as error:
        print(f"Artifact review skipped: {error}")
        eval_review_tiles = pd.DataFrame(columns=["tile", "group", "artifact_type"])

    if val_counts != (117, 119) or test_counts != (1003, 994):
        raise ValueError(
            f"Unexpected BMAD split counts (normal, abnormal): validation {val_counts}; test {test_counts}."
        )
    eval_val.data = [path for path, label in zip(eval_val.data, eval_val.label) if label == 0]
    eval_val.label = [0] * len(eval_val.data)
    split_identity = {
        "validation": sorted(str(Path(tile).relative_to(eval_data)) for tile in eval_val.data),
        "test": sorted(
            (str(Path(tile).relative_to(eval_data)), label)
            for tile, label in zip(eval_test.data, eval_test.label)
        ),
        "artifact_review": eval_review_tiles.assign(
            tile=[str(Path(tile).relative_to(eval_data)) for tile in eval_review_tiles["tile"]]
        ).to_dict("records"),
    }
    review_panels = {}
    profiles = {}

    eval_rows, eval_status, eval_results = [], [], {}
    for name, experiment, variant, reused_in in eval_experiments:
        label = f"{experiment} · {variant}"
        print(f"Checking {label} ...", flush=True)
        identity = {"Experiment": experiment, "Variant": variant, "Run ID": name}
        origin = {"Checkpoint source": "", "Dataset URL": ""}
        try:
            checkpoint, detail = eval_select_checkpoint(name)
            dataset_name, dataset_url = eval_checkpoint_origin(checkpoint) if checkpoint else ("", "")
            checkpoint_source = (
                dataset_name
                if dataset_url
                else reports.eval_source_id(ctx.settings.checkpoint_sources.get(name, ""))
            )
            try:
                cfg, config_source = eval_load_config(name, checkpoint) if checkpoint else (None, "")
            except (OSError, ValueError, KeyError, yaml.YAMLError) as error:
                print(f"  Checkpoint config unavailable for cache lookup: {error}", flush=True)
                cfg, config_source = None, ""
            history_sources = eval_history_sources(name, checkpoint)
            history_hash = [
                reports.eval_file_hash(Path(path)) if Path(path).is_file() else "missing"
                for path in history_sources
            ] or None
            config_hash = (
                reports.eval_json_hash(
                    {key: value for key, value in cfg.items() if key not in {"save_path", "data_root"}}
                )
                if cfg
                else None
            )
            report_id = store.eval_report_identity(name, split_identity, config_hash, history_hash)
            if checkpoint:
                print(f"  Checkpoint source: {dataset_url or dataset_name}", flush=True)
            checkpoint_hash = (
                reports.eval_file_hash(checkpoint)
                if checkpoint
                and (ctx.settings.eval_mode != "fresh" or ctx.settings.publish_eval_results)
                else None
            )
            if name in eval_legacy and not ctx.settings.run_tag:
                checkpoint_slug = eval_legacy[name][1][0]
            else:
                run_id, _ = eval_candidates(name)
                checkpoint_slug = eval_short_slugs.get(name) if not ctx.settings.run_tag else None
                checkpoint_slug = checkpoint_slug or "ecr4ad-bmad-compact-" + run_id.replace("_", "-")
                if len(checkpoint_slug) > 50:
                    checkpoint_slug = f"{checkpoint_slug[:33].rstrip('-')}-{hashlib.sha256(checkpoint_slug.encode()).hexdigest()[:16]}"
            with tempfile.TemporaryDirectory(prefix="bmad-report-") as directory:
                report_output = Path(directory)
                reused = store.eval_restore_report(
                    name, checkpoint_slug, report_output, report_id, checkpoint_hash, checkpoint_source
                )
                if reused:
                    row = (
                        pd.read_csv(report_output / "comparison.csv", keep_default_na=False)
                        .iloc[0]
                        .to_dict()
                    )
                    scores = pd.read_csv(
                        report_output / f"{name}_test_scores.csv", float_precision="round_trip"
                    )
                    review_panels[name] = review.eval_load_review(report_output)
                    profiles[name] = json.loads((report_output / "profile.json").read_text())
                    history_plot = report_output / f"{name}_validation_auroc.png"
                    if history_plot.is_file():
                        review.eval_show_saved_plot(history_plot)
                else:
                    blocker = fresh_eval_blocker(ctx.settings, eval_device)
                    if blocker:
                        detail = f"No compatible saved evaluation. {blocker}"
                        print(f"  Skipped: {detail}", flush=True)
                        eval_status.append({**identity, "Status": "Skipped", "Detail": detail})
                        continue
                    if name not in EVAL_CHECKPOINTS and (
                        checkpoint is None or checkpoint.is_relative_to(eval_input)
                    ):

                        def validate_remote(path):
                            chosen, issue = eval_select_checkpoint(name, (path,))
                            if chosen is None:
                                raise ValueError(issue)

                        remote = ctx.artifacts.fetch_manifest_checkpoint(name, validate_remote)
                        if remote:
                            checkpoint, _ = remote
                    if checkpoint is None:
                        print(f"  Skipped: {detail}", flush=True)
                        eval_status.append({**identity, "Status": "Skipped", "Detail": detail})
                        continue
                    dataset_name, dataset_url = eval_checkpoint_origin(checkpoint)
                    checkpoint_source = dataset_name if dataset_url else checkpoint_source
                    cfg, config_source = eval_load_config(name, checkpoint)
                    history_sources = eval_history_sources(name, checkpoint)
                    config_hash = reports.eval_json_hash(
                        {
                            key: value
                            for key, value in cfg.items()
                            if key not in {"save_path", "data_root"}
                        }
                    )
                    history_hash = [
                        reports.eval_file_hash(Path(path)) if Path(path).is_file() else "missing"
                        for path in history_sources
                    ] or None
                    report_id = store.eval_report_identity(
                        name, split_identity, config_hash, history_hash
                    )
                    row, scores = eval_one(
                        name, checkpoint, eval_val, eval_test, report_output, cfg, config_source
                    )
                    row["Checkpoint source"], row["Dataset URL"] = dataset_name, dataset_url
                    try:
                        row["Validation AUROC history"] = eval_draw_history(
                            name, history_sources, report_output
                        )
                    except (OSError, ValueError, KeyError) as error:
                        row["Validation AUROC history"] = "Unreadable · check CSV"
                        print(f"  Validation AUROC history for {name}: {error}")
                    pd.DataFrame([row]).to_csv(report_output / "comparison.csv", index=False)
                    (report_output / "profile.json").write_text(json.dumps(profiles[name], indent=2))
                    (report_output / "training_config.json").write_text(json.dumps(cfg, indent=2))
                    (report_output / "paper_references.json").write_text(
                        json.dumps(
                            {
                                group: eval_paper_reference(name, group)
                                for group in ("E1", "E2", "E3", "E4", "E5", "E6")
                            },
                            indent=2,
                        )
                    )
                    if name in review_panels and review_panels[name]["maps"]:
                        panel = review_panels[name]
                        review.eval_save_review(
                            report_output,
                            {key: panel[key] for key in ("outcomes", "artifacts")},
                            panel["maps"],
                            panel["images"],
                        )
                        if checkpoint_hash is None:
                            checkpoint_hash = reports.eval_file_hash(checkpoint)
                        store.eval_save_report(
                            checkpoint_slug, report_output, report_id, checkpoint_hash, checkpoint_source
                        )
                    else:
                        print(
                            "  No reusable report published because review maps were unavailable.",
                            flush=True,
                        )
                for path in report_output.iterdir():
                    if path.name.startswith(name + "_"):
                        shutil.copy2(path, eval_output / path.name)
            origin = {key: row.get(key, "") for key in origin}
            row.update({**identity, "Also used in": reused_in, **eval_paper_reference(name, experiment)})
            metric_text = " | ".join(f"{key} {row[key]:.4f}" for key in eval_metrics)
            print(f"  Result · {metric_text} | {row['Test tiles']} test tiles", flush=True)
            eval_results[label] = (scores, {})
            eval_rows.append(row)
            eval_status.append(
                {
                    **identity,
                    **origin,
                    "Status": "Evaluated",
                    "Detail": "Reused saved results" if reused else str(checkpoint),
                }
            )
        except Exception as error:
            detail = f"{type(error).__name__}: {error}"
            print(f"  Error: {detail}", flush=True)
            if EVAL_VERBOSE_ERRORS:
                print(traceback.format_exc(), flush=True)
            eval_status.append({**identity, **origin, "Status": "Error", "Detail": detail})
        finally:
            if eval_device.type == "cuda":
                torch.cuda.empty_cache()

    status_table = pd.DataFrame(eval_status)
    status_table.to_csv(eval_output / "evaluation_status.csv", index=False)
    issues = status_table[status_table["Status"] != "Evaluated"]
    if not issues.empty:
        display(issues[["Experiment", "Variant", "Status", "Detail"]])
    if eval_rows:
        columns = [
            "Experiment",
            "Variant",
            "Also used in",
            *eval_metrics,
            "Threshold",
            "Test tiles",
            "Weights",
        ]
        paper_columns = ["Paper reference", *eval_paper_metric_cols, "Comparison note"]
        summary = pd.DataFrame(eval_rows)
        summary = summary[
            columns
            + paper_columns
            + [
                "Paper URL",
                "Checkpoint source",
                "Dataset URL",
                "E3 audit",
                "Run ID",
                "Checkpoint",
                "Config",
                "Validation AUROC history",
            ]
        ]
        summary.to_csv(eval_output / "comparison.csv", index=False)
        # Match the paper's units in the displayed table. The CSV keeps measured scores in 0–1 units.
        measured = ["AUROC", "AP", "F1-max", "TPR", "FPR"]
        report = summary[
            [
                "Experiment",
                "Variant",
                "Also used in",
                *measured,
                *paper_columns,
                "Threshold",
                "Test tiles",
                "Weights",
                "Validation AUROC history",
            ]
        ].copy()
        report[measured] *= 100
        report = report.rename(columns={metric: f"BMAD {metric} (%)" for metric in measured})
        display(
            report.round(
                {
                    **dict.fromkeys(eval_paper_metric_cols, 2),
                    **{f"BMAD {metric} (%)": 2 for metric in measured},
                }
            )
        )
        print("Paper:", EVAL_PAPER_URL)

        plot_metrics = summary[eval_metrics].copy()
        plot_metrics.index = summary["Experiment"] + " · " + summary["Variant"]
        ax = plot_metrics.plot.barh(figsize=(10, max(4, len(summary) * 0.6)))
        ax.invert_yaxis()
        ax.set(xlim=(0, 1), xlabel="Score", ylabel="", title="BMAD held-out test comparison")
        ax.grid(axis="x", alpha=0.25)
        ax.figure.tight_layout()
        ax.figure.savefig(eval_output / "metrics.png", dpi=160, bbox_inches="tight")
        plt.show()

        fig, ax = plt.subplots(figsize=(8, 6))
        for name, (scores, _) in eval_results.items():
            fpr, tpr, _ = roc_curve(scores["label"], scores["anomaly_score"])
            ax.plot(fpr, tpr, label=name)
        ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
        ax.set(
            xlabel="False positive rate", ylabel="True positive rate", title="BMAD held-out ROC curves"
        )
        ax.legend(loc="lower right", fontsize=8)
        fig.savefig(eval_output / "roc_curves.png", dpi=160, bbox_inches="tight")
        plt.show()

        eval_draw_distributions(eval_results, eval_rows, eval_output)
        from IPython.display import Markdown

        display(Markdown("### Computational profile"))
        profile_table = pd.DataFrame.from_dict(profiles, orient="index").rename_axis("Run ID")
        profile_table.to_csv(eval_output / "computational_profile.csv")
        display(
            profile_table.style.format(
                {
                    col: "{:.2f}"
                    for col in ("Forward images/s", "Counted GFLOPs/tile", "Equivalent GMACs/tile")
                    if col in profile_table
                },
                na_rep="—",
            )
        )
        print(
            "Forward at 224×224, three warm-up batches and ten timed batches. Operation estimates cover registered PyTorch operators; two FLOPs per equivalent MAC."
        )
        eval_final_grids(eval_rows)
        print("Saved tables, per-tile scores, and plots to", eval_output)
    return {row["Run ID"] for row in eval_rows}
