import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def eval_draw_history(name, sources, output):
    if not sources:
        return "Unavailable · no history CSV found"
    segments = []
    for path in sources:
        frame = pd.read_csv(path)
        if "epoch" in frame:
            epoch = pd.to_numeric(frame["epoch"])
        else:
            # Full BMAD uses 5,088 training tiles and batch size 32 (159 updates per epoch).
            epoch = pd.to_numeric(frame["iteration"]) / (5088 // 32)
        points = pd.DataFrame({"epoch": epoch, "val_auroc": pd.to_numeric(frame["val_auroc"])})
        points = points.dropna().sort_values("epoch")
        if (
            points.empty
            or not np.isfinite(points.to_numpy()).all()
            or (points["epoch"] < 0).any()
            or not points["val_auroc"].between(0, 1).all()
        ):
            raise ValueError(f"Invalid validation samples in {path}")
        segments.append(points.assign(source=str(path)))
    pd.concat(segments).to_csv(output / f"{name}_validation_auroc.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for index, points in enumerate(segments, 1):
        # Independent segments avoid drawing a line across a resumed run with missing history.
        ax.plot(points["epoch"], points["val_auroc"], marker="o", markersize=3, label=f"History {index}")
    ax.set(
        title=f"Validation AUROC · {name}",
        xlabel="Training epoch",
        ylabel="Validation AUROC",
        ylim=(0, 1.02),
    )
    if len(segments) > 1:
        ax.legend()
    fig.savefig(output / f"{name}_validation_auroc.png", dpi=160)
    plt.show()
    plt.close(fig)
    return f"Available · {sum(len(points) for points in segments)} observations"


def eval_draw_distributions(results, rows, output):
    relative = all(row["Threshold"] > 0 for row in rows)
    values_by_model = {}
    for row in rows:
        label = f"{row['Experiment']} · {row['Variant']}"
        scores, _ = results[label]
        threshold = row["Threshold"]
        values = scores["anomaly_score"] / threshold if relative else scores["anomaly_score"] - threshold
        values_by_model[label] = (scores, values)
    if relative:
        bins = np.linspace(0, 2.5, 36)
    else:
        pooled = np.concatenate([values for _, values in values_by_model.values()])
        low, high = np.percentile(pooled, [1, 99])
        bins = np.linspace(min(low, 0) - 1e-8, max(high, 0) + 1e-8, 36)
    hist_max = 0
    for scores, values in values_by_model.values():
        for truth in (0, 1):
            subset = values[scores["label"].eq(truth)]
            if len(subset):
                hist_max = max(hist_max, 100 * np.histogram(subset, bins=bins)[0].max() / len(subset))
    for start in range(0, len(rows), 6):
        page = rows[start : start + 6]
        fig, axes = plt.subplots(
            (len(page) + 1) // 2,
            2,
            figsize=(12, 3.5 * ((len(page) + 1) // 2)),
            squeeze=False,
            layout="constrained",
        )
        for ax, row in zip(axes.flat, page):
            label = f"{row['Experiment']} · {row['Variant']}"
            scores, values = values_by_model[label]
            for truth, title, color in ((0, "Normal", "#326e9c"), (1, "Abnormal", "#b64836")):
                subset = values[scores["label"].eq(truth)]
                if len(subset):
                    ax.hist(
                        subset,
                        bins=bins,
                        weights=np.full(len(subset), 100 / len(subset)),
                        histtype="stepfilled",
                        alpha=0.35,
                        color=color,
                        label=f"{title} (n={len(subset)})",
                    )
            ax.axvline(1 if relative else 0, color="black", linestyle="--", label="Validation cutoff")
            ax.set(
                title=label,
                xlabel="Score / cutoff" if relative else "Score minus cutoff",
                ylabel="% of class per bin",
                xlim=(bins[0], bins[-1]),
                ylim=(0, max(1, 1.05 * hist_max)),
            )
            ax.legend(fontsize=8)
        for ax in list(axes.flat)[len(page) :]:
            ax.set_visible(False)
        if relative:
            fig.suptitle("BMAD score distributions · zoom to 2.5 times the cutoff")
        fig.savefig(output / f"score_distributions_{start // 6 + 1}.png", dpi=160)
        plt.show()
        plt.close(fig)
