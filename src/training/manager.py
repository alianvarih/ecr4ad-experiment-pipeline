from src.training.backup import checkpoint_publisher
from src.pipeline.paths import SOURCE
import os
import sys
import re
import time
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor

import torch
import yaml


def run_training(
    ctx,
    EXPERIMENT,
    MODE,
    CKPT,
    RUN_DIR,
    CONFIG_PATH,
    runner,
    TOTAL,
    slug,
    TRAIN_MODULE,
    is_e6,
    LEGACY,
    compact_dataset,
):
    print("=" * 65, flush=True)
    print("SECTION 5 — EXPERIMENT MANAGER", flush=True)
    print("Experiment:", EXPERIMENT, flush=True)
    print("Trainer:", MODE, flush=True)
    print("Checkpoint:", CKPT, flush=True)
    print("Configured iterations:", TOTAL, flush=True)
    print("=" * 65, flush=True)

    # ---------------------------------------------------------------
    # A. Read checkpoint progress dynamically
    # ---------------------------------------------------------------

    def checkpoint_iteration(path):
        if not path.is_file():
            return 0

        state = torch.load(path, map_location="cpu", weights_only=False)

        iteration = int(state["iteration"])
        saved_total = int(state["total_iters"])
        del state

        if saved_total != TOTAL:
            raise RuntimeError(
                f"Checkpoint training budget {saved_total} " f"does not match configuration {TOTAL}"
            )

        if not 0 <= iteration <= TOTAL:
            raise RuntimeError("Invalid checkpoint iteration")

        return iteration

    # Avoid repeatedly deserializing a large checkpoint if unchanged.
    _progress_cache = {"signature": None, "iteration": 0}

    def read_progress():
        if not CKPT.is_file():
            return 0

        stat = CKPT.stat()
        signature = (stat.st_size, stat.st_mtime_ns)

        if signature == _progress_cache["signature"]:
            return _progress_cache["iteration"]

        try:
            iteration = checkpoint_iteration(CKPT)
        except Exception as exc:
            # Trainer may be writing the checkpoint right now.
            print(
                "[MONITOR] Checkpoint temporarily unreadable; " "will retry:", str(exc)[:160], flush=True
            )
            return _progress_cache["iteration"]

        _progress_cache["signature"] = signature
        _progress_cache["iteration"] = iteration
        return iteration

    CURRENT = checkpoint_iteration(CKPT)

    print(f"[RECOVERY] Saved progress: {CURRENT}/{TOTAL}", flush=True)

    # A completed experiment must never restart.
    is_mnist = EXPERIMENT.startswith("mnist_")
    needs_best_weights = is_mnist or EXPERIMENT in {"e1_dinomaly_8l", "e2_middle_8l"}
    repair_backup = (
        CURRENT >= TOTAL
        and needs_best_weights
        and CKPT.parent == RUN_DIR
        and ctx.settings.action == "train"
        and ctx.settings.auto_backup
        and not ctx.settings.smoke_test
    )
    if CURRENT >= TOTAL and not repair_backup:
        print("[COMPLETE] Training already finished.", flush=True)
        print("[COMPLETE] No retraining necessary.", flush=True)
        if is_mnist:
            state = torch.load(CKPT, map_location="cpu", mmap=True, weights_only=False)
            history_size = len(state.get("validation_history", {}))
            del state
            print(
                f"Validation history: {history_size} observations"
                if history_size
                else "Validation history unavailable for this checkpoint."
            )

    elif ctx.settings.action == "checkpoint":
        print("[INSPECT] Checkpoint-only mode.", flush=True)
        if CKPT.is_file():
            state = torch.load(CKPT, map_location="cpu", weights_only=False)
            print("Best validation AUROC:", state.get("max_auroc"))
            del state

    else:

        # -----------------------------------------------------------
        # B. Validate and prepare training
        # -----------------------------------------------------------

        assert runner.is_file(), f"Missing trainer: {runner}"
        assert CONFIG_PATH.is_file(), f"Missing config: {CONFIG_PATH}"
        assert ctx.settings.action == "train"

        training_config = yaml.safe_load(CONFIG_PATH.read_text())
        batch_size = int(training_config["batch_size"]["value"])

        active = subprocess.run(["pgrep", "-af", "src.training."], capture_output=True, text=True)

        active_trainers = [
            line
            for line in active.stdout.splitlines()
            if re.search(r"python(?:\d+(?:\.\d+)?)?\s+-u\s+-m\s+src\.training\.", line)
        ]

        if active_trainers:
            raise RuntimeError("Another training process is running:\n" + "\n".join(active_trainers))

        train_env = os.environ.copy()

        train_env["PYTHONPATH"] = os.pathsep.join(
            [
                str(SOURCE),
                str(SOURCE / "original_ecr4ad"),
                str(SOURCE / "original_ecr4ad/networks"),
                os.environ.get("PYTHONPATH", ""),
            ]
        )

        train_env.update(
            {
                "WANDB_MODE": "disabled" if os.environ.get("WANDB_MODE") == "disabled" else "offline",
                "WANDB_DIR": str(ctx.root),
                "CUDA_VISIBLE_DEVICES": "0",
                "PYTHONUNBUFFERED": "1",
                "ECR4AD_CONFIG": str(CONFIG_PATH),
                "ECR4AD_EXPERIMENT_ID": slug,
            }
        )

        if CURRENT < TOTAL:
            use_cpu = ctx.settings.train_device == "cpu" or not torch.cuda.is_available()
            if use_cpu:
                train_env["CUDA_VISIBLE_DEVICES"] = ""
                print("[TRAINING] Using CPU. Enable a CUDA GPU for faster full training.", flush=True)
            else:
                print("[TRAINING] Using CUDA GPU.", flush=True)
            if EXPERIMENT == "mnist_e6_clip":
                weights = ctx.artifacts.essential_weights(
                    "clip_vit_b16_weights", ("ViT-B-16.pt", "ViT-B-16.[0-9]*.pt")
                )
                train_env["ECR4AD_CLIP_WEIGHTS"] = str(weights)
            elif is_mnist or is_e6:
                weights = ctx.artifacts.essential_weights(
                    "dinov2_small_register_weights", ("dinov2_vits14_reg4_pretrain.pth",)
                )
                train_env["ECR4AD_DINOV2_WEIGHTS"] = str(weights)
            else:
                weights = ctx.artifacts.essential_weights(
                    "conch_weights",
                    ("pytorch_model.bin", "conch_pytorch_model.bin"),
                    minimum_size=500_000_001,
                )
                train_env["ECR4AD_CONCH_WEIGHTS"] = str(weights)

        DO_BACKUP = bool(ctx.settings.auto_backup and not ctx.settings.smoke_test)

        if MODE == "legacy":
            DATASET_ID = f"{ctx.settings.kaggle_username}/{LEGACY['dataset']}"
        else:
            DATASET_ID = f"{ctx.settings.kaggle_username}/{compact_dataset}"

        BACKUP_ROOT = ctx.root / "experiment_backups" / slug

        # Keep these meanings separate:
        # attempted = submitted to Kaggle
        # verified = confirmed in the published Kaggle file listing
        LAST_ATTEMPTED = CURRENT
        LAST_VERIFIED = None

        backup_future = None
        executor = None

        if DO_BACKUP:

            token = os.environ.get("KAGGLE_API_TOKEN")
            if not token:
                try:
                    from kaggle_secrets import UserSecretsClient

                    token = UserSecretsClient().get_secret("KAGGLE_API_TOKEN")
                except ImportError:
                    pass
            assert token, "KAGGLE_API_TOKEN secret not found"

            backup_env = train_env.copy()
            backup_env["KAGGLE_API_TOKEN"] = token

            BACKUP_ROOT.mkdir(parents=True, exist_ok=True)

            print("[BACKUP] Dataset:", DATASET_ID, flush=True)

            publish_checkpoint = checkpoint_publisher(
                dataset_id=DATASET_ID,
                backup_env=backup_env,
                backup_root=BACKUP_ROOT,
                checkpoint=CKPT,
                run_dir=RUN_DIR,
                config_path=CONFIG_PATH,
                trainer=runner,
                experiment=EXPERIMENT,
                mode=MODE,
                total=TOTAL,
                training_config=training_config,
                needs_best_weights=needs_best_weights,
                checkpoint_iteration=checkpoint_iteration,
            )
            executor = ThreadPoolExecutor(max_workers=1)

            def submit_backup(iteration):
                print(f"[BACKUP] Queued iteration {iteration}", flush=True)
                return executor.submit(publish_checkpoint, iteration)

            def collect_backup_result(future):
                nonlocal LAST_VERIFIED

                if future is None or not future.done():
                    return

                try:
                    iteration, verified = future.result()

                    if verified:
                        LAST_VERIFIED = iteration
                    else:
                        print(
                            f"[BACKUP STATUS] {iteration}: " "not confirmed in persistent storage.",
                            flush=True,
                        )

                except Exception as exc:
                    print("[BACKUP ERROR] Background worker:", exc, flush=True)

        # -----------------------------------------------------------
        if repair_backup:
            try:
                _, verified = publish_checkpoint(CURRENT)
                if not verified:
                    raise RuntimeError(
                        "Completed locally. Rerun Section 5 to retry backup without training."
                    )
            finally:
                executor.shutdown(wait=True)
            print("[COMPLETE] Final backup verified. Skipped training.")
            return

        # C. Start training immediately
        # -----------------------------------------------------------

        print("\n" + "=" * 65, flush=True)
        print(f"[TRAINING] {EXPERIMENT} | {CURRENT}/{TOTAL}", flush=True)
        print("[TRAINING] Module:", TRAIN_MODULE, flush=True)
        print("=" * 65, flush=True)

        process = subprocess.Popen(
            [sys.executable, "-u", "-m", TRAIN_MODULE],
            cwd=ctx.root,
            env=train_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        def show_training_output():
            for line in process.stdout:
                message = line.strip()

                if not message:
                    continue

                if re.match(r"^\d+%\|", message):
                    continue

                print(message, flush=True)

        output_thread = threading.Thread(target=show_training_output, daemon=True)
        output_thread.start()

        steps_per_epoch = max(1, (len(ctx.mnist_train) if is_mnist else 5088) // batch_size)

        backup_interval = steps_per_epoch * ctx.settings.backup_every_epochs

        if DO_BACKUP:
            print(f"[MONITOR] Backup every ~{backup_interval} iterations.", flush=True)
        else:
            print("[BACKUP] Disabled. Training checkpoints are saved locally.", flush=True)

        # An existing local checkpoint is backed up in the background
        # while the trainer starts, rather than delaying GPU training.
        if DO_BACKUP and CURRENT > 0:
            backup_future = submit_backup(CURRENT)

        # -----------------------------------------------------------
        # D. Monitor training without blocking on backup publication
        # -----------------------------------------------------------

        try:
            while process.poll() is None:
                time.sleep(20)

                current = read_progress()

                if not DO_BACKUP:
                    continue

                if backup_future is not None and backup_future.done():
                    collect_backup_result(backup_future)
                    backup_future = None

                should_backup = current > LAST_ATTEMPTED and current - LAST_ATTEMPTED >= backup_interval

                if should_backup and backup_future is None:
                    LAST_ATTEMPTED = current
                    backup_future = submit_backup(current)

        except BaseException:
            print("[STOP] Notebook interrupted. Stopping trainer.", flush=True)
            process.terminate()

            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()

            if executor is not None:
                executor.shutdown(wait=False, cancel_futures=True)

            raise

        # -----------------------------------------------------------
        # E. Finalize experiment and checkpoint
        # -----------------------------------------------------------

        exit_code = process.wait()
        output_thread.join(timeout=10)

        final_iteration = read_progress()

        print("\n" + "=" * 65, flush=True)
        print("[RESULT] Training exit code:", exit_code, flush=True)
        print(f"[RESULT] Saved iteration: {final_iteration}/{TOTAL}", flush=True)

        if DO_BACKUP:

            # Finish any outstanding backup task before submitting
            # the final checkpoint.
            if backup_future is not None:
                print("[BACKUP] Finishing outstanding upload...", flush=True)
                collect_backup_result(backup_future if backup_future.done() else None)

                if not backup_future.done():
                    try:
                        backup_future.result()
                    except Exception as exc:
                        print("[BACKUP ERROR]", exc, flush=True)

                    collect_backup_result(backup_future)

            # Always attempt to publish the final checkpoint,
            # including when the last periodic upload was unverified.
            if final_iteration > 0 and (final_iteration != LAST_VERIFIED):
                print("[BACKUP] Publishing final saved checkpoint...", flush=True)
                backup_future = submit_backup(final_iteration)
                backup_future.result()
                collect_backup_result(backup_future)

            executor.shutdown(wait=True)

        if exit_code != 0:
            raise RuntimeError(
                f"Training failed with exit code {exit_code}. "
                f"Local checkpoint is at iteration {final_iteration}."
            )

        if final_iteration != TOTAL:
            raise RuntimeError(f"Training incomplete: {final_iteration}/{TOTAL}")

        print("\n[SUCCESS] TRAINING COMPLETED", flush=True)
        print("[SUCCESS] Experiment:", EXPERIMENT, flush=True)
        print("[SUCCESS] Checkpoint:", CKPT, flush=True)

        if DO_BACKUP:
            if LAST_VERIFIED == final_iteration:
                print("[SUCCESS] Final backup verified on Kaggle.", flush=True)
            else:
                print(
                    "[WARNING] Training completed, but the final " "Kaggle backup is NOT verified.",
                    flush=True,
                )
                print(
                    "[WARNING] Preserve this runtime and checkpoint "
                    "until a persistent copy is confirmed.",
                    flush=True,
                )


def run_selected(ctx):
    mnist_full_references = {
        "e3": "E3 frozen/frozen",
        "e4": "E4 regularizer-free control",
        "e5": "E5 deep-layer reference",
        "e3_bottleneck_frozen_decoder_frozen": "E3 frozen/frozen",
        "e5_deep": "E5 deep-layer reference",
        "e6": "E6 DINOv2 reference",
        "e6_dinov2": "E6 DINOv2 reference",
        "mnist_e6_dinov2": "E6 DINOv2 reference",
    }
    comparison = mnist_full_references.get(ctx.selection_request[1])
    for run in ctx.run_queue:
        if ctx.settings.action == "checkpoint" and ctx.settings.fetch_checkpoints and not run["CKPT"].is_file():
            raise FileNotFoundError(f"No compatible checkpoint found for {run['EXPERIMENT']}.")
        if ctx.settings.action == "checkpoint" and ctx.settings.eval_mode == "reuse_only" and not ctx.settings.fetch_checkpoints:
            print(f"[INSPECT] {run['EXPERIMENT']}: saved-report lookup runs in Section 6.", flush=True)
            continue
        if ctx.settings.action == "checkpoint" and not run["CKPT"].is_file():
            next_step = (
                "Section 6 checks for a completed checkpoint."
                if ctx.settings.eval_mode == "fresh"
                else "Section 6 checks for saved results first and fetches a checkpoint only if needed."
            )
            print(
                f"[INSPECT] {run['EXPERIMENT']}: No working or attached checkpoint selected. {next_step}",
                flush=True,
            )
            continue
        if (
            ctx.settings.stage == 2
            and ctx.settings.action == "train"
            and run["EXPERIMENT"] == "mnist_e2_full"
            and comparison
        ):
            checkpoint = run["CKPT"]
            if (
                not checkpoint.is_file()
                or ctx.mnist_checkpoint_validators["mnist_e2_full"](checkpoint) < run["TOTAL"]
            ):
                print(
                    f"[REFERENCE] Attach the completed MNIST E2d/E2e checkpoint for {comparison}.",
                    flush=True,
                )
                continue
            print(f"[REFERENCE] Reusing completed MNIST E2d/E2e for {comparison}.", flush=True)
            continue
        run_training(ctx, **run)
