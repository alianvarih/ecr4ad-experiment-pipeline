import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from sklearn.metrics import roc_auc_score, roc_curve
from src.evaluation.review import show_review_heading, eval_load_review, draw_review_outcomes


def display_mnist_metrics(result, compare_mnist_runs=False):
    metrics = ["AUROC", "AP", "F1-max", "TPR", "FPR"]
    report = result.rename(columns={metric: f"{metric} (%)" for metric in metrics})
    for metric in metrics:
        report[f"{metric} (%)"] = (result[metric] * 100).round(2)
    if not compare_mnist_runs:
        display(report)
    return report


def mnist_digit_display_values(per_digit):
    report = per_digit.rename(
        columns={"images": "Images", "median_score": "Median score", "flagged_rate": "Flagged (%)"}
    ).copy()
    report["Flagged (%)"] *= 100
    return report


def display_mnist_digits(per_digit):
    display(mnist_digit_display_values(per_digit).round({"Median score": 5, "Flagged (%)": 2}))


def draw_mnist_comparison(comparison, outputs, report_dir, prefix):
    from textwrap import fill

    labels = [result["Experiment"] for result in outputs]
    palette = plt.get_cmap("tab10" if len(labels) <= 10 else "tab20").colors
    colors = dict(zip(labels, palette))
    score_tables = {}
    digit_tables = {}
    history_tables = {}
    thresholds = {}
    for result in outputs:
        label, run_id, directory = result["Experiment"], result["Run ID"], result["Directory"]
        score_tables[label] = pd.read_csv(
            directory / f"{run_id}_test_scores.csv", float_precision="round_trip"
        )
        digits = pd.read_csv(directory / f"{run_id}_per_digit.csv", index_col="digit")
        digit_tables[label] = mnist_digit_display_values(digits)
        thresholds[label] = float(result["Threshold"])
        history_path = directory / "validation_history.csv"
        if history_path.is_file():
            history_tables[label] = pd.read_csv(history_path).sort_values("epoch")

    display(Markdown("### Held-out test comparison"))
    display(comparison)
    digit_table = pd.concat(digit_tables, axis=1, names=["Model", "Metric"]).reindex(range(10))
    digit_table.index.name = "Digit"
    digit_table.to_csv(report_dir / f"{prefix}_per_digit.csv")
    formats = {"Images": "{:.0f}", "Median score": "{:.5f}", "Flagged (%)": "{:.2f}"}
    display(Markdown("### Results by digit"))
    display(digit_table.style.format({key: formats[key[1]] for key in digit_table.columns}, na_rep="—"))
    print("Flagged percentages use each model’s own validation cutoff.")

    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    for label, scores in score_tables.items():
        fpr, tpr, _ = roc_curve(scores["label"], scores["anomaly_score"])
        auroc = roc_auc_score(scores["label"], scores["anomaly_score"])
        flagged, abnormal = scores["anomaly_score"].ge(thresholds[label]), scores["label"].eq(1)
        ax.plot(fpr, tpr, color=colors[label], label=f"{label} · {auroc:.2%}")
        ax.scatter(
            flagged[~abnormal].mean(), flagged[abnormal].mean(), color=colors[label], s=30, zorder=3
        )
    ax.plot([0, 1], [0, 1], "--", color="grey", alpha=0.55)
    ax.set(
        xlim=(0, 1),
        ylim=(0, 1.02),
        xlabel="False positive rate",
        ylabel="True positive rate",
        title="MNIST held-out ROC · dots mark validation cutoffs",
    )
    ax.legend(loc="lower right", fontsize=8)
    fig.savefig(report_dir / f"{prefix}_roc.png", dpi=160)
    plt.show()
    plt.close(fig)

    use_ratio = all(threshold > 0 for threshold in thresholds.values())
    center = 1 if use_ratio else 0
    axis_label = "Score ÷ validation cutoff" if use_ratio else "Score − validation cutoff"
    relative_scores = {
        label: (
            scores["anomaly_score"] / thresholds[label]
            if use_ratio
            else scores["anomaly_score"] - thresholds[label]
        )
        for label, scores in score_tables.items()
    }
    # Give each model's central scores space without letting a few outliers set the axes.
    central_ranges = np.array([np.percentile(values, [1, 99]) for values in relative_scores.values()])
    low = min(central_ranges[:, 0].min(), center)
    high = max(central_ranges[:, 1].max(), center)
    padding = max(0.03 * (high - low), 1e-8 * max(1, abs(center)))
    bins = np.linspace(low - padding, high + padding, 36)
    hist_max = 0
    for label, relative in relative_scores.items():
        for truth in (0, 1):
            values = relative[score_tables[label]["label"].eq(truth)]
            percentages = np.histogram(values, bins=bins)[0] * (100 / len(values))
            hist_max = max(hist_max, percentages.max())
    for start in range(0, len(labels), 4):
        page = labels[start : start + 4]
        fig, axes = plt.subplots(
            2, len(page), squeeze=False, figsize=(4.1 * len(page), 7), sharey="row", layout="constrained"
        )
        for column, label in enumerate(page):
            scores = score_tables[label]
            relative = relative_scores[label]
            hist, boxplot = axes[:, column]
            for truth, category, color in ((0, "Normal 0–4", "#326e9c"), (1, "Abnormal 5–9", "#b64836")):
                values = relative[scores["label"].eq(truth)]
                hist.hist(
                    values,
                    bins=bins,
                    weights=np.full(len(values), 100 / len(values)),
                    color=color,
                    alpha=0.38,
                    histtype="stepfilled",
                    label=category,
                )
            hist.axvline(center, color="black", linestyle="--", linewidth=1)
            hist.set(
                xlim=(bins[0], bins[-1]),
                title=fill(label, 31),
                xlabel=axis_label,
                ylim=(0, 1.05 * hist_max),
            )
            hist.title.set_color(colors[label])
            boxes = boxplot.boxplot(
                [relative[scores["digit"].eq(digit)] for digit in range(10)],
                patch_artist=True,
                flierprops={"markersize": 2, "alpha": 0.35},
            )
            for digit, box in enumerate(boxes["boxes"]):
                box.set_facecolor("#a9d0ec" if digit <= 4 else "#ffc49a")
            boxplot.axhline(center, color="black", linestyle="--", linewidth=1)
            boxplot.axvline(5.5, color="grey", linestyle=":")
            boxplot.set_xticks(range(1, 11), range(10))
            boxplot.set(ylim=(bins[0], bins[-1]), xlabel="Digit")
        axes[0, 0].set_ylabel("% of class per bin")
        axes[0, 0].legend(fontsize=8)
        axes[1, 0].set_ylabel(axis_label)
        fig.suptitle(
            f"MNIST score distributions · {center} = validation cutoff\n"
            "Shared zoom shows each model’s central 98% of scores and the cutoff",
            fontsize=12,
        )
        fig.savefig(report_dir / f"{prefix}_score_distributions_{start // 4 + 1}.png", dpi=160)
        plt.show()
        plt.close(fig)

    display(Markdown("### Validation AUROC across epochs"))
    stability = []
    if history_tables:
        fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    for label in labels:
        points = history_tables.get(label)
        if points is None or points.empty:
            stability.append({"Model": label, "History": "Unavailable"})
            continue
        best, last = points.loc[points["val_auroc"].idxmax()], points.iloc[-1]
        stability.append(
            {
                "Model": label,
                "History": f"{len(points)} observations",
                "Best AUROC (%)": 100 * best["val_auroc"],
                "Best epoch": best["epoch"],
                "Final AUROC (%)": 100 * last["val_auroc"],
                "Final epoch": last["epoch"],
            }
        )
        ax.plot(points["epoch"], points["val_auroc"], color=colors[label], marker=".", label=label)
        ax.scatter(best["epoch"], best["val_auroc"], color=colors[label], marker="*", s=95, zorder=4)
    stability_table = pd.DataFrame(stability).set_index("Model")
    stability_table.to_csv(report_dir / f"{prefix}_validation_auroc.csv")
    display(stability_table.round(2).fillna("—"))
    if any(not points.empty for points in history_tables.values()):
        ax.set(
            xlabel="Epoch", ylabel="Validation AUROC", title="MNIST validation AUROC · stars mark peaks"
        )
        ax.legend(fontsize=8)
        fig.savefig(report_dir / f"{prefix}_validation_auroc.png", dpi=160)
        plt.show()
        plt.close(fig)
    elif history_tables:
        plt.close(fig)

    draw_mnist_comparison_outcomes(outputs, report_dir, prefix)


def draw_mnist_comparison_outcomes(outputs, report_dir, prefix):
    show_review_heading()
    for start in range(0, len(outputs), 4):
        models = [
            (result["Experiment"], float(result["Threshold"]), eval_load_review(result["Directory"]))
            for result in outputs[start : start + 4]
        ]
        draw_review_outcomes(models, report_dir / f"{prefix}_outcomes_{start // 4 + 1}.png")


def pairwise_digit_results(model, scores, threshold):
    row = {"Model": model}
    for normal, abnormal in ((1, 7), (3, 8)):
        pair = scores.loc[scores["digit"].isin((normal, abnormal))]
        row[f"{normal} vs {abnormal} AUROC (%)"] = 100 * roc_auc_score(
            pair["digit"].eq(abnormal), pair["anomaly_score"]
        )
        for digit in (normal, abnormal):
            row[f"{digit} flagged (%)"] = (
                100 * pair.loc[pair["digit"] == digit, "anomaly_score"].ge(threshold).mean()
            )
    return row
