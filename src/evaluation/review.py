import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def eval_show_saved_plot(path):
    from IPython.display import Image as NotebookImage, display

    display(NotebookImage(filename=str(path)))


def eval_save_review(output, panels, maps, images):
    keys = list(maps)
    (output / "review.json").write_text(json.dumps({"panels": panels, "keys": keys}, default=str))
    arrays = {}
    for index, key in enumerate(keys):
        arrays[f"map_{index}"] = maps[key]
        arrays[f"image_{index}"] = images[key]
    np.savez_compressed(output / "review_arrays.npz", **arrays)


from matplotlib.colors import FuncNorm, LinearSegmentedColormap

# Same rendering and color calibration as the LaTeX report.
REVIEW_COLORS = LinearSegmentedColormap.from_list(
    "cutoff_error",
    [
        (0, "#1b1663"),
        (0.24, "#225fbc"),
        (0.43, "#51c2e0"),
        (0.5, "#fff2b0"),
        (0.72, "#f99232"),
        (1, "#a41227"),
    ],
)


def review_color_norm(maps, threshold):
    values = np.concatenate([error.ravel() for error in maps.values()])
    low, high = np.percentile(values, [1, 99.5])
    low = min(low, threshold - 1e-7)
    high = max(high, threshold + 1e-7)
    levels, colors = [low], [0.0]
    for lower, upper, midpoint, end in ((low, threshold, 0.25, 0.5), (threshold, high, 0.75, 1.0)):
        interior = values[(values > lower) & (values < upper)]
        if len(interior):
            median = np.median(interior)
            if lower + 1e-9 < median < upper - 1e-9:
                levels.append(median)
                colors.append(midpoint)
        levels.append(upper)
        colors.append(end)
    return FuncNorm(
        (lambda x: np.interp(x, levels, colors), lambda x: np.interp(x, colors, levels)),
        vmin=low,
        vmax=high,
    )


def draw_error_overlay(axis, image, reconstruction_error, norm):
    axis.imshow(image, cmap="gray", vmin=0, vmax=255)
    height, width = image.shape[:2]
    axis.imshow(
        reconstruction_error,
        cmap=REVIEW_COLORS,
        norm=norm,
        alpha=0.64,
        extent=(-0.5, width - 0.5, height - 0.5, -0.5),
    )


def add_review_colorbar(fig, norm, threshold, **kwargs):
    color = plt.cm.ScalarMappable(norm=norm, cmap=REVIEW_COLORS)
    bar = fig.colorbar(color, extend="both", **kwargs)
    bar.set_ticks(
        [norm.vmin, threshold, norm.vmax],
        labels=[f"{norm.vmin:.4f}", f"{threshold:.4f}", f"{norm.vmax:.4f}"],
    )
    return bar


def clean_review_axes(axes):
    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(False)


def draw_review_outcomes(models, path, show=True):
    from textwrap import fill

    fig, axes = plt.subplots(
        len(models),
        5,
        squeeze=False,
        layout="constrained",
        figsize=(10.5, 1.27 * len(models) + 0.32),
        gridspec_kw={"width_ratios": [1, 1, 1, 1, 0.08]},
    )
    clean_review_axes(axes[:, :4])
    for column, code in enumerate(("TP", "TN", "FP", "FN")):
        axes[0, column].set_title(code, fontsize=10)
    for index, (name, threshold, review) in enumerate(models):
        axes[index, 0].set_ylabel(fill(name, 20) + f"\nCutoff {threshold:.5f}", fontsize=8)
        if not review["maps"]:
            axes[index, 4].axis("off")
            continue
        norm = review_color_norm(review["maps"], threshold)
        bar = add_review_colorbar(fig, norm, threshold, cax=axes[index, 4])
        bar.ax.tick_params(labelsize=7)
        for column, item in enumerate(review["outcomes"]):
            axis = axes[index, column]
            if isinstance(item, dict):
                key = item["image_index"]
                score = item.get("anomaly_score")
                count = f"{item['count']:,}"
                detail = f"digit {item['digit']}" if key is not None else ""
            else:
                title, key, score = item
                count = title.rsplit("=", 1)[-1]
                detail = f"tile {Path(key).stem}" if key is not None else ""
            if key not in review["maps"] or key not in review["images"]:
                axis.text(
                    0.5,
                    0.5,
                    f"No example\nn={count}",
                    ha="center",
                    va="center",
                    transform=axis.transAxes,
                )
                continue
            draw_error_overlay(axis, review["images"][key], review["maps"][key], norm)
            axis.set_xlabel(f"n={count} · {detail}\nScore {score:.5f}", fontsize=7.1)
    fig.savefig(path, dpi=165, bbox_inches="tight", pad_inches=0.08)
    if show:
        plt.show()
    plt.close(fig)


def draw_review_artifacts(models, path):
    from textwrap import fill

    tiles = {}
    for _, _, review in models:
        for title, key, _ in review.get("artifacts", []):
            if key in review["images"]:
                tiles.setdefault(key, (title, review["images"][key]))
    if not tiles:
        return
    fig, axes = plt.subplots(
        len(tiles),
        len(models) + 1,
        squeeze=False,
        layout="constrained",
        figsize=(9.8, 1.39 * len(tiles)),
    )
    clean_review_axes(axes)
    axes[0, 0].set_title("Source tile", fontsize=9)
    for index, (title, image) in enumerate(tiles.values()):
        axis = axes[index, 0]
        axis.imshow(image)
        caption = title.split("\n")[0].replace(" · ", "\n")
        caption = caption.replace("Normal without artifact", "Clean normal")
        caption = caption.replace("Metastatic without artifact", "Clean metastatic")
        axis.set_xlabel(caption, fontsize=7.5)
    for column, (name, threshold, review) in enumerate(models, start=1):
        axes[0, column].set_title(fill(name, 21) + f"\nCutoff {threshold:.5f}", fontsize=8.5)
        norm = review_color_norm(review["maps"], threshold)
        scores = {key: score for _, key, score in review.get("artifacts", [])}
        for index, key in enumerate(tiles):
            axis = axes[index, column]
            if key not in scores or key not in review["maps"] or key not in review["images"]:
                axis.text(0.5, 0.5, "No example", ha="center", va="center", transform=axis.transAxes)
                continue
            draw_error_overlay(axis, review["images"][key], review["maps"][key], norm)
            score = scores[key]
            decision = "Flagged" if score >= threshold else "Passed"
            axis.set_xlabel(f"{decision} · {score:.5f}", fontsize=7.4)
        bar = add_review_colorbar(
            fig,
            norm,
            threshold,
            ax=axes[:, column],
            orientation="horizontal",
            shrink=0.86,
            pad=0.035,
            aspect=16,
        )
        bar.ax.tick_params(labelsize=6, rotation=35)
    fig.savefig(path, dpi=165, bbox_inches="tight", pad_inches=0.08)
    plt.show()
    plt.close(fig)


def show_review_heading(heading="Representative prediction outcomes"):
    from IPython.display import Markdown, display

    display(Markdown("### " + heading))
    print(
        "Each model uses its own color scale. The middle tick marks the cutoff; cooler colors show lower local error and warmer colors show higher local error."
    )


def eval_load_review(output):
    review = json.loads((output / "review.json").read_text())
    with np.load(output / "review_arrays.npz", allow_pickle=False) as arrays:
        return {
            **review["panels"],
            "maps": {key: arrays[f"map_{index}"] for index, key in enumerate(review["keys"])},
            "images": {key: arrays[f"image_{index}"] for index, key in enumerate(review["keys"])},
        }
