from pathlib import Path
from src.evaluation.metrics import get_gaussian_kernel, score_images

from src.evaluation.protocol import EVAL_BATCH_SIZE, EVAL_CASES

import shutil
import tempfile
from contextlib import contextmanager

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm


@contextmanager
def eval_local_checkpoint(checkpoint, eval_input):
    if not checkpoint.is_relative_to(eval_input):
        yield checkpoint
        return
    size = checkpoint.stat().st_size
    if shutil.disk_usage(tempfile.gettempdir()).free < size:
        print("  Loading from Kaggle Input (insufficient temporary disk space).", flush=True)
        yield checkpoint
        return
    with tempfile.TemporaryDirectory(prefix="bmad-eval-") as directory:
        local = Path(directory) / checkpoint.name
        with checkpoint.open("rb") as source, local.open("wb") as output, tqdm(
            total=size, desc="Copy checkpoint", unit="B", unit_scale=True, leave=False
        ) as progress:
            for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
                output.write(block)
                progress.update(len(block))
        if local.stat().st_size != size:
            raise OSError("Checkpoint copy size differs from the source.")
        yield local


@torch.inference_mode()
def eval_score(model, dataset, examples=(), split="tiles", *, eval_device):
    loader = DataLoader(
        dataset, batch_size=EVAL_BATCH_SIZE, shuffle=False, pin_memory=eval_device.type == "cuda"
    )
    gaussian = get_gaussian_kernel(kernel_size=5, sigma=4).to(eval_device)
    records, heatmaps = [], {}
    with tqdm(total=len(dataset), desc=split, unit="image", leave=True) as progress:
        for images, labels, paths in loader:
            # Default collation turns MNIST integer IDs into tensors.
            if isinstance(paths, torch.Tensor):
                paths = paths.tolist()
            scores, maps = score_images(model, images.to(eval_device), gaussian)
            scores = scores.cpu().numpy()
            records.extend(zip(paths, labels.tolist(), scores.tolist()))
            for index, path in enumerate(paths):
                if path in examples:
                    heatmaps[path] = maps[index].cpu().numpy()
            progress.update(len(images))
    return pd.DataFrame(records, columns=["tile", "label", "anomaly_score"]), heatmaps


def eval_case_examples(scores):
    examples = {}
    for code, _, truth, prediction in EVAL_CASES:
        subset = scores[(scores["label"] == truth) & (scores["predicted_abnormal"] == prediction)]
        ordered = subset.sort_values(["anomaly_score", "tile"])
        examples[code] = (len(ordered), ordered.iloc[len(ordered) // 2] if len(ordered) else None)
    return examples


@torch.inference_mode()
def eval_profile(model, device, dataset, trainable):
    import time

    x = dataset[0][0].unsqueeze(0).to(device)
    info = {
        "Total parameters": sum(p.numel() for p in model.parameters()),
        "Optimizer parameters": trainable,
        "Device": str(device),
        "Batch": EVAL_BATCH_SIZE,
        "Input": str(tuple(x.shape[1:])),
        "Precision": str(x.dtype),
    }
    if device.type == "cuda":
        info["Device"] = torch.cuda.get_device_name(device)
    try:
        # Count supported forward matrix multiplications and convolutions directly.
        # CPU-side ATen events record tensor shapes even when the kernels run on CUDA.
        import warnings
        from torch.profiler import profile, ProfilerActivity

        with warnings.catch_warnings():
            # This profile contains one forward pass and one collection cycle.
            warnings.filterwarnings(
                "ignore",
                message=r"Warning: Profiler clears events at the end of each cycle.*",
                category=UserWarning,
                module=r"torch\.profiler\.profiler",
            )
            with profile(
                activities=[ProfilerActivity.CPU], record_shapes=True, with_flops=True
            ) as trace:
                model(x)
        ops = sum(event.flops or 0 for event in trace.events())
        if ops <= 0:
            raise RuntimeError("No supported floating-point operations were counted")
        info.update(
            {
                "Counted GFLOPs/tile": ops / 1e9,
                "Equivalent GMACs/tile": ops / 2e9,
                "Coverage": "Profiler-supported operations (partial estimate)",
            }
        )
    except Exception as error:
        info["Operation count issue"] = str(error)
    x = x.repeat(EVAL_BATCH_SIZE, 1, 1, 1)
    for _ in range(3):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    for _ in range(10):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    info["Forward images/s"] = round(10 * len(x) / (time.perf_counter() - start), 2)
    return info
