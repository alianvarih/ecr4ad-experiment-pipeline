from src.data.mnist import MNISTAnomalyDataset, build_mnist_splits, validate_official_split


def prepare(ctx):
    import gzip
    import shutil
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import numpy as np
    from torchvision.datasets import MNIST

    ctx.mnist_root = ctx.root / "data/mnist"
    mnist_raw = ctx.mnist_root / "MNIST" / "raw"
    mnist_files = [filename.removesuffix(".gz") for filename, _ in MNIST.resources]

    def mnist_source_files(folder):
        files = {}
        for name in mnist_files:
            raw, compressed = folder / name, folder / f"{name}.gz"
            if raw.is_file():
                files[name] = raw
            elif compressed.is_file():
                files[name] = compressed
        return files if len(files) == len(mnist_files) else {}

    def stage_mnist(sources):
        ctx.mnist_root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=ctx.mnist_root) as staging:
            raw_dir = Path(staging) / "MNIST" / "raw"
            raw_dir.mkdir(parents=True)
            for name, source in sources.items():
                opener = gzip.open if source.suffix == ".gz" else open
                with opener(source, "rb") as stream, (raw_dir / name).open("wb") as target:
                    shutil.copyfileobj(stream, target)
            staged_train = MNIST(staging, train=True)
            staged_test = MNIST(staging, train=False)
            validate_official_split(staged_train, staged_test)
            mnist_raw.mkdir(parents=True, exist_ok=True)
            for name in mnist_files:
                (raw_dir / name).replace(mnist_raw / name)
        return next(iter(sources.values())).parent

    def restore_mnist_from(folder):
        candidates = sorted(
            {
                file.parent
                for file in folder.rglob(f"{mnist_files[0]}*")
                if file.is_file() and mnist_source_files(file.parent)
            }
        )
        if len(candidates) > 1:
            raise ValueError(f"Multiple complete MNIST inputs found. Set MNIST_INPUT_DIR: {candidates}")
        return stage_mnist(mnist_source_files(candidates[0])) if candidates else None

    if ctx.settings.mnist_input_dir:
        mnist_sources = mnist_source_files(Path(ctx.settings.mnist_input_dir))
        if not mnist_sources:
            raise FileNotFoundError("MNIST_INPUT_DIR must contain all four original MNIST IDX files.")
        print("MNIST input:", stage_mnist(mnist_sources))
    elif not all((mnist_raw / name).is_file() for name in mnist_files):
        restored = ctx.artifacts.load_essential(
            "mnist_data", (mnist_files[0], f"{mnist_files[0]}.gz"), restore_mnist_from
        )
        if restored is not None:
            print("MNIST input:", restored)

    mnist_cached = all((mnist_raw / name).is_file() for name in mnist_files)
    if not mnist_cached:
        print("Downloading MNIST through torchvision.")
    try:
        mnist_official_train = MNIST(ctx.mnist_root, train=True, download=not mnist_cached)
        mnist_official_test = MNIST(ctx.mnist_root, train=False)
    except RuntimeError as error:
        raise RuntimeError(
            "MNIST could not be loaded. Enable Kaggle Internet for the download, or attach "
            "all four original IDX files in one Kaggle input folder."
        ) from error

    validate_official_split(mnist_official_train, mnist_official_test)
    ctx.mnist_train, ctx.mnist_calibration, ctx.mnist_monitor = build_mnist_splits(
        mnist_official_train, ctx.settings.mnist_split_seed
    )
    ctx.mnist_test = MNISTAnomalyDataset(mnist_official_test, np.arange(len(mnist_official_test)))
    print(f"MNIST monitoring set: {len(ctx.mnist_monitor)} balanced held-out digits.")
    print(
        f"MNIST ready with seed {ctx.settings.mnist_split_seed}. "
        f"Train {len(ctx.mnist_train):,}, calibration {len(ctx.mnist_calibration):,}, test {len(ctx.mnist_test):,}."
    )

    # Match the training loader's drop_last=True policy.
    if not 1 <= ctx.settings.mnist_batch_size <= len(ctx.mnist_train) or ctx.settings.mnist_epochs < 1:
        raise ValueError("MNIST needs a positive epoch count and at least one full batch.")
    ctx.mnist_steps_per_epoch = len(ctx.mnist_train) // ctx.settings.mnist_batch_size
    ctx.mnist_total_iters = ctx.settings.mnist_epochs * ctx.mnist_steps_per_epoch
    ctx.mnist_eval_period = ctx.mnist_steps_per_epoch
    print(
        f"MNIST full-run schedule: {ctx.settings.mnist_epochs} epochs, "
        f"{ctx.mnist_steps_per_epoch:,} updates per epoch, {ctx.mnist_total_iters:,} total. "
        "Validation is scheduled once per epoch."
    )
