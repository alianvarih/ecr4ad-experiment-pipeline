from src.evaluation.protocol import EVAL_BATCH_SIZE
import json
import shutil
from pathlib import Path
from functools import partial
import yaml
import numpy as np
import torch
from src.models.factory import build_model
from src.evaluation.metrics import f1_score_max
from src.evaluation import review as panels, reports as saved_reports, scoring
from src.evaluation.device import select_eval_device, fresh_eval_blocker
from src.evaluation.mnist_plots import (
    display_mnist_metrics,
    display_mnist_digits,
    draw_mnist_comparison,
    pairwise_digit_results,
)
from src.data.mnist import NORMAL_MAX_DIGIT, TEST_SIZE, TEST_NORMALS


def evaluate(ctx):
    import tempfile
    import matplotlib.pyplot as plt
    import pandas as pd
    from IPython.display import Markdown, display
    from PIL import Image
    from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
    from torch.utils.data import Subset

    eval_project, eval_input = ctx.root, ctx.input_dir
    eval_device = select_eval_device(ctx.settings.eval_device)
    eval_score = partial(scoring.eval_score, eval_device=eval_device)
    eval_local_checkpoint = partial(scoring.eval_local_checkpoint, eval_input=ctx.input_dir)
    store = saved_reports.ReportStore(ctx)

    compare_mnist_runs = len(ctx.run_queue) > 1

    def load_mnist_eval_model(cfg, checkpoint):
        model = build_model(cfg)
        with eval_local_checkpoint(checkpoint) as local:
            state = torch.load(local, map_location="cpu", mmap=True, weights_only=False)
            model.load_state_dict(state["model"], strict=True)
            history = state.get("validation_history", {})
            del state
        model.encoder.requires_grad_(False)
        return model.to(eval_device).eval(), history

    def mnist_eval_dataset(dataset, backbone):
        if backbone == "clip_vit_b16":
            from src.data.mnist import MNISTAnomalyDataset

            return MNISTAnomalyDataset(dataset.source, dataset.indices, backbone)
        return dataset

    mnist_profile_metrics = [
        "Total parameters",
        "Trainable parameters",
        "Counted GFLOPs/image",
        "Equivalent GMACs/image",
        "Forward images/s",
        "Device",
        "Batch",
        "Input",
        "Precision",
    ]

    def measure_mnist_profile(model, dataset):
        trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        try:
            profile = scoring.eval_profile(model, eval_device, dataset, trainable)
        except (RuntimeError, ValueError, OSError, MemoryError) as error:
            return {
                "Total parameters": sum(parameter.numel() for parameter in model.parameters()),
                "Trainable parameters": trainable,
                "Device": str(eval_device),
                "Batch": EVAL_BATCH_SIZE,
                "Profile status": f"Benchmark failed: {error}",
            }
        profile["Trainable parameters"] = profile.pop("Optimizer parameters")
        profile = {key.replace("/tile", "/image"): value for key, value in profile.items()}
        profile["Profile status"] = "Forward benchmark measured"
        return profile

    def restore_mnist_profile(output):
        path = output / "computational_profile.csv"
        try:
            table = pd.read_csv(path)
        except FileNotFoundError:
            return {}, "No profile was saved"
        except (OSError, ValueError) as error:
            return {}, f"Saved profile could not be read: {error}"
        if len(table) != 1:
            return {}, "Saved profile should contain one benchmark row"
        profile = table.iloc[0].dropna().to_dict()
        if all(
            key in profile for key in ("Total parameters", "Trainable parameters", "Forward images/s")
        ):
            return profile, ""
        return profile, "Saved profile is incomplete"

    def evaluate_mnist_run(run, output):
        experiment = run["EXPERIMENT"]
        label = ctx.run_labels[experiment]
        conditioned = experiment in ctx.mnist_conditioned_runs
        checkpoint = run["CKPT"]
        try:
            iteration = (
                ctx.mnist_checkpoint_validators[experiment](checkpoint) if checkpoint.is_file() else None
            )
        except (OSError, ValueError, RuntimeError) as error:
            print(f"  Checkpoint unavailable for evaluation: {error}", flush=True)
            iteration = None
        completed = iteration == run["TOTAL"]
        cfg = {
            key: entry["value"] for key, entry in yaml.safe_load(run["CONFIG_PATH"].read_text()).items()
        }
        expected_backbone = "clip_vit_b16" if experiment == "mnist_e6_clip" else "dinov2reg_vit_small_14"
        if (cfg["dataset"], cfg["backbone"], cfg["enable_ecr"]) != (
            "MNIST",
            expected_backbone,
            conditioned,
        ):
            raise ValueError("Checkpoint configuration does not match the selected MNIST run.")
        report_id = store.eval_report_identity(
            experiment, cfg["split_sha256"], cfg["configuration_sha256"]
        )
        checkpoint_source = ctx.artifacts.artifact_path_source(checkpoint)
        if checkpoint.is_relative_to(eval_input):
            checkpoint_source = store.eval_mounted_id(checkpoint)
        checkpoint_source = checkpoint_source or saved_reports.eval_source_id(
            ctx.settings.checkpoint_sources.get(experiment, "")
        )
        checkpoint_hash = (
            saved_reports.eval_file_hash(checkpoint)
            if completed and (ctx.settings.eval_mode != "fresh" or ctx.settings.publish_eval_results)
            else None
        )
        if store.eval_restore_report(
            experiment, run["compact_dataset"], output, report_id, checkpoint_hash, checkpoint_source
        ):
            result = pd.read_csv(output / "comparison.csv", keep_default_na=False)
            result["Experiment"] = label
            report = display_mnist_metrics(result, compare_mnist_runs)
            if not compare_mnist_runs:
                display_mnist_digits(
                    pd.read_csv(output / f"{experiment}_per_digit.csv", index_col="digit")
                )
                for suffix in ("scores_by_digit", "roc", "validation_auroc"):
                    plot = output / f"{experiment}_{suffix}.png"
                    if plot.is_file():
                        panels.eval_show_saved_plot(plot)
            else:
                print(f"  {label} · AUROC {result.at[0, 'AUROC']:.2%}", flush=True)
            profile, issue = restore_mnist_profile(output)
            if not issue:
                profile["Profile status"] = "Reused saved benchmark"
            elif not completed:
                profile["Profile status"] = f"{issue}. Attach the completed checkpoint to measure it."
            elif fresh_eval_blocker(ctx.settings, eval_device):
                profile["Profile status"] = f"{issue}. Benchmark skipped in this session."
            else:
                print(
                    f"Measuring missing computational profile for {label} using the completed checkpoint.",
                    flush=True,
                )
                try:
                    model, _ = load_mnist_eval_model(cfg, checkpoint)
                    profile = measure_mnist_profile(
                        model, mnist_eval_dataset(ctx.mnist_test, expected_backbone)
                    )
                    del model
                except (RuntimeError, ValueError, OSError, MemoryError) as error:
                    profile["Profile status"] = f"Benchmark failed: {error}"
                else:
                    pd.DataFrame([profile]).to_csv(output / "computational_profile.csv", index=False)
                    if "Forward images/s" in profile:
                        store.eval_save_report(
                            run["compact_dataset"], output, report_id, checkpoint_hash, checkpoint_source
                        )
            if not compare_mnist_runs:
                panels.show_review_heading()
                panels.draw_review_outcomes(
                    [(label, float(result.at[0, "Threshold"]), panels.eval_load_review(output))],
                    output / f"{experiment}_outcomes.png",
                )
            return report, profile
        blocker = fresh_eval_blocker(ctx.settings, eval_device)
        if blocker:
            raise FileNotFoundError(
                f"No compatible saved validation/test results for {label}. {blocker}"
            )
        if not completed or checkpoint.is_relative_to(eval_input):

            def validate_remote(path):
                step = ctx.mnist_checkpoint_validators[experiment](path)
                if step != run["TOTAL"]:
                    raise ValueError(
                        f"{label} is at iteration {step:,}/{run['TOTAL']:,}. Resume training before final evaluation."
                    )
                return step

            remote = ctx.artifacts.fetch_manifest_checkpoint(experiment, validate_remote)
            if remote:
                checkpoint, iteration = remote
                checkpoint_source = ctx.artifacts.artifact_path_source(checkpoint) or checkpoint_source
        if iteration is None:
            raise FileNotFoundError(
                f"No completed checkpoint for {label}. Check the embedded manifest and Kaggle Internet, "
                "or attach the completed checkpoint in Kaggle Inputs."
            )
        if iteration != run["TOTAL"]:
            raise ValueError(
                f"{label} is at iteration {iteration:,}/{run['TOTAL']:,}. Resume training before final evaluation."
            )
        print(
            f"Evaluating {label} at iteration {iteration:,} on {eval_device}: {checkpoint}", flush=True
        )
        if eval_device.type == "cpu":
            print(
                "CPU evaluation will first score normal validation images, then the 10,000 test images. "
                "Keep this session running until the results are saved.",
                flush=True,
            )
        model, history = load_mnist_eval_model(cfg, checkpoint)
        calibration_dataset = mnist_eval_dataset(ctx.mnist_calibration, expected_backbone)
        test_dataset = mnist_eval_dataset(ctx.mnist_test, expected_backbone)
        calibration, _ = eval_score(model, IndexedMNIST(calibration_dataset), split="MNIST calibration")
        if not calibration["label"].eq(0).all():
            raise ValueError("Threshold calibration must contain only normal digits.")
        calibration.rename(columns={"tile": "calibration_index"}).to_csv(
            output / "calibration_scores.csv", index=False
        )
        threshold = float(np.percentile(calibration["anomaly_score"], 95))
        test, _ = eval_score(model, IndexedMNIST(test_dataset), split="MNIST held-out test")
        test = test.rename(columns={"tile": "image_index"})
        test["digit"] = [
            int(ctx.mnist_test.source.targets[int(ctx.mnist_test.indices[index])])
            for index in test["image_index"]
        ]
        y = test["label"]
        scores = test["anomaly_score"]
        test["predicted_abnormal"] = scores >= threshold
        if (
            len(test) != TEST_SIZE
            or int(y.sum()) != TEST_SIZE - TEST_NORMALS
            or not y.eq(test["digit"].gt(NORMAL_MAX_DIGIT)).all()
        ):
            raise ValueError("Unexpected official MNIST test split or binary labels.")
        test.to_csv(output / f"{experiment}_test_scores.csv", index=False)

        result = pd.DataFrame(
            [
                {
                    "Experiment": label,
                    "AUROC": roc_auc_score(y, scores),
                    "AP": average_precision_score(y, scores),
                    "F1-max": f1_score_max(y, scores),
                    "TPR": test.loc[y == 1, "predicted_abnormal"].mean(),
                    "FPR": test.loc[y == 0, "predicted_abnormal"].mean(),
                    "Threshold": threshold,
                    "Test images": len(test),
                    "Checkpoint": str(checkpoint),
                    "Validation history": f"{len(history)} observations" if history else "Unavailable",
                }
            ]
        )
        result.to_csv(output / "comparison.csv", index=False)
        report = display_mnist_metrics(result, compare_mnist_runs)

        per_digit = test.groupby("digit").agg(
            images=("label", "size"),
            median_score=("anomaly_score", "median"),
            flagged_rate=("predicted_abnormal", "mean"),
        )
        per_digit.to_csv(output / f"{experiment}_per_digit.csv")
        if not compare_mnist_runs:
            display_mnist_digits(per_digit)
        else:
            print(f"  {label} · AUROC {result.at[0, 'AUROC']:.2%}", flush=True)
        fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
        from matplotlib.patches import Patch

        boxes = ax.boxplot(
            [test.loc[test["digit"] == digit, "anomaly_score"] for digit in range(10)], patch_artist=True
        )
        for digit, box in enumerate(boxes["boxes"]):
            box.set_facecolor("#a9d0ec" if digit <= 4 else "#ffc49a")
        ax.set_xticks(range(1, 11), range(10))
        ax.axvline(5.5, color="grey", linestyle=":")
        cutoff = ax.axhline(
            threshold, color="black", linestyle="--", label=f"Flag at score ≥ {threshold:.5f}"
        )
        ax.legend(
            handles=[
                Patch(facecolor="#a9d0ec", label="Normal digits 0–4"),
                Patch(facecolor="#ffc49a", label="Anomalous digits 5–9"),
                cutoff,
            ]
        )
        ax.set(title=f"{label} · anomaly scores by digit", xlabel="Digit", ylabel="Anomaly score")
        fig.savefig(output / f"{experiment}_scores_by_digit.png", dpi=160)
        if not compare_mnist_runs:
            plt.show()
        plt.close(fig)

        fpr, tpr, _ = roc_curve(y, scores)
        fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
        ax.plot(fpr, tpr, label=f"AUROC {result.at[0, 'AUROC']:.3f}")
        ax.plot([0, 1], [0, 1], "--", color="grey")
        operating_fpr, operating_tpr = result.at[0, "FPR"], result.at[0, "TPR"]
        ax.scatter(
            operating_fpr,
            operating_tpr,
            color="#bd472b",
            zorder=3,
            label=f"Validation cutoff {threshold:.5f} · FPR {operating_fpr:.2%}, TPR {operating_tpr:.2%}",
        )
        ax.axvline(operating_fpr, ymin=0, ymax=operating_tpr, color="#bd472b", alpha=0.35, linestyle=":")
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.set(
            xlabel="False positive rate", ylabel="True positive rate", title=f"{label} · held-out ROC"
        )
        ax.legend()
        fig.savefig(output / f"{experiment}_roc.png", dpi=160)
        if not compare_mnist_runs:
            plt.show()
        plt.close(fig)

        if history:
            points = pd.DataFrame(
                [
                    (int(step), epoch, auroc)
                    for step, (epoch, auroc) in history.items()
                    if int(step) <= iteration
                ],
                columns=["iteration", "epoch", "val_auroc"],
            ).sort_values("iteration")
            points["best_so_far_auroc"] = points["val_auroc"].cummax()
            points.to_csv(output / "validation_history.csv", index=False)
            best = points.loc[points["val_auroc"].idxmax()]
            last = points.iloc[-1]
            best_text = f"Max AUROC: {best['val_auroc']:.2%} at epoch {best['epoch']:g}"
            last_text = f"Last validation AUROC: {last['val_auroc']:.2%} at epoch {last['epoch']:g}"
            if not compare_mnist_runs:
                print(best_text)
                print(last_text)
            fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
            ax.plot(points["epoch"], points["val_auroc"], marker="o", markersize=4, label="Observed")
            ax.step(
                points["epoch"],
                points["best_so_far_auroc"],
                where="post",
                linestyle="--",
                color="#bd472b",
                label="Best so far",
            )
            ax.scatter(best["epoch"], best["val_auroc"], marker="*", s=125, color="#bd472b", zorder=4)
            ax.scatter(
                last["epoch"],
                last["val_auroc"],
                marker="s",
                s=45,
                facecolors="none",
                edgecolors="black",
                zorder=5,
            )
            low, high = points["val_auroc"].min(), points["val_auroc"].max()
            padding = max(0.015, (high - low) * 0.2)
            ax.set(
                title=f"{label} · validation AUROC\n{best_text} · {last_text}",
                xlabel="Epoch",
                ylabel="AUROC",
                ylim=(max(0, low - padding), min(1.02, high + padding)),
            )
            ax.legend()
            fig.savefig(output / f"{experiment}_validation_auroc.png", dpi=160)
            if not compare_mnist_runs:
                plt.show()
            plt.close(fig)
        elif not compare_mnist_runs:
            print("Validation AUROC history unavailable in this checkpoint.")

        profile = measure_mnist_profile(model, test_dataset)
        pd.DataFrame([profile]).to_csv(output / "computational_profile.csv", index=False)

        draw_mnist_outcomes(model, test_dataset, test, threshold, output, experiment)
        if checkpoint_hash is None:
            checkpoint_hash = saved_reports.eval_file_hash(checkpoint)
        (output / "training_config.json").write_text(json.dumps(cfg, indent=2))
        store.eval_save_report(
            run["compact_dataset"], output, report_id, checkpoint_hash, checkpoint_source
        )
        return report, profile

    class IndexedMNIST:
        def __init__(self, dataset):
            self.dataset = dataset

        def __len__(self):
            return len(self.dataset)

        def __getitem__(self, index):
            image, label, _ = self.dataset[index]
            return image, label, index

    def draw_mnist_outcomes(model, test_dataset, test, threshold, output, experiment):
        cases = scoring.eval_case_examples(test.rename(columns={"image_index": "tile"}))
        selected = [int(row["tile"]) for _, row in cases.values() if row is not None]
        # Subset keeps the original test indices returned by IndexedMNIST.
        _, maps = eval_score(
            model, Subset(IndexedMNIST(test_dataset), selected), selected, "Outcome examples"
        )
        missing = sorted(set(selected) - maps.keys())
        if missing:
            raise RuntimeError(f"Reconstruction maps missing for test image IDs {missing}.")
        images = {}
        outcomes = []
        for case, _, _, _ in scoring.EVAL_CASES:
            count, row = cases[case]
            if row is None:
                outcomes.append({"outcome": case, "count": count, "image_index": None})
                continue
            index = int(row["tile"])
            image, digit = ctx.mnist_test.source[int(ctx.mnist_test.indices[index])]
            image = image.resize((224, 224), Image.Resampling.BICUBIC)
            images[index] = np.asarray(image)
            outcomes.append(
                {
                    "outcome": case,
                    "count": count,
                    "image_index": index,
                    "digit": int(digit),
                    "anomaly_score": float(row["anomaly_score"]),
                }
            )
        panels.eval_save_review(output, {"outcomes": outcomes}, maps, images)
        pd.DataFrame(outcomes).to_csv(output / f"{experiment}_outcomes.csv", index=False)
        if not compare_mnist_runs:
            panels.show_review_heading()
        review = {"outcomes": outcomes, "maps": maps, "images": images}
        panels.draw_review_outcomes(
            [(ctx.run_labels[experiment], threshold, review)],
            output / f"{experiment}_outcomes.png",
            show=not compare_mnist_runs,
        )

    if ctx.settings.smoke_test:
        return set()
    else:
        reports, mnist_profiles, comparison_outputs = [], [], []
        for run in ctx.run_queue:
            print(f"Checking {ctx.run_labels[run['EXPERIMENT']]} ...", flush=True)
            try:
                with tempfile.TemporaryDirectory(prefix="mnist-report-") as directory:
                    report_output = Path(directory)
                    try:
                        result, profile = evaluate_mnist_run(run, report_output)
                    finally:
                        files = list(report_output.iterdir())
                        if files:
                            output = eval_project / "results" / "evaluation" / run["slug"]
                            output.mkdir(parents=True, exist_ok=True)
                            for path in files:
                                shutil.copy2(path, output / path.name)
                    reports.append(result)
                    comparison_outputs.append(
                        {
                            "Experiment": ctx.run_labels[run["EXPERIMENT"]],
                            "Run ID": run["EXPERIMENT"],
                            "Directory": output,
                            "Threshold": result.at[0, "Threshold"],
                        }
                    )
                    mnist_profiles.append(
                        {
                            "Run ID": run["EXPERIMENT"],
                            "Experiment": ctx.run_labels[run["EXPERIMENT"]],
                            **profile,
                        }
                    )
                    print("MNIST results:", output)
            except (FileNotFoundError, PermissionError, ValueError, RuntimeError) as error:
                print(f"{run['EXPERIMENT']}: {error}", flush=True)
        if reports and compare_mnist_runs:
            comparison = pd.concat(reports, ignore_index=True)
            output = eval_project / "results" / "evaluation"
            prefix = f"mnist_{ctx.selection}" + (
                f"_{ctx.settings.run_tag}" if ctx.settings.run_tag else ""
            )
            comparison.to_csv(output / f"{prefix}_comparison.csv", index=False)
            draw_mnist_comparison(comparison, comparison_outputs, output, prefix)
        if comparison_outputs:
            pair_rows = []
            for item in comparison_outputs:
                scores = pd.read_csv(
                    item["Directory"] / f"{item['Run ID']}_test_scores.csv", float_precision="round_trip"
                )
                pair_rows.append(pairwise_digit_results(item["Experiment"], scores, item["Threshold"]))
            pairs = pd.DataFrame(pair_rows).set_index("Model")
            prefix = f"mnist_{ctx.selection}" + (
                f"_{ctx.settings.run_tag}" if ctx.settings.run_tag else ""
            )
            pairs.to_csv(eval_project / "results/evaluation" / f"{prefix}_digit_pairs.csv")
            display(Markdown("### Fine-grained digit separation"))
            display(pairs.round(2))
        if mnist_profiles:
            display(Markdown("### MNIST computational profile"))
            columns = [
                "Run ID",
                "Experiment",
                *mnist_profile_metrics,
                "Profile status",
                "Coverage",
                "Operation count issue",
            ]
            profile_table = pd.DataFrame(mnist_profiles).reindex(columns=columns)
            output = eval_project / "results" / "evaluation"
            name = f"mnist_{ctx.selection}_computational_profile" + (
                f"_{ctx.settings.run_tag}" if ctx.settings.run_tag else ""
            )
            profile_table.to_csv(output / f"{name}.csv", index=False)
            shown = profile_table.drop(columns=["Coverage", "Operation count issue"], errors="ignore")
            shown = shown.set_index("Run ID")
            digits = dict.fromkeys(
                ["Counted GFLOPs/image", "Equivalent GMACs/image", "Forward images/s"], "{:.2f}"
            )
            display(shown.style.format(digits, na_rep="—"))
            print(
                "Forward-only throughput uses three warm-up and ten timed batches. "
                "FLOP estimates cover profiler-supported operations; two FLOPs per equivalent MAC."
            )
            for row in mnist_profiles:
                if row.get("Operation count issue"):
                    print(
                        f"{row['Run ID']} · operation count unavailable: {row['Operation count issue']}"
                    )
        return {item["Run ID"] for item in comparison_outputs}
