import re
import json
import shutil
import subprocess
import time
import torch


def checkpoint_publisher(
    *,
    dataset_id,
    backup_env,
    backup_root,
    checkpoint,
    run_dir,
    config_path,
    trainer,
    experiment,
    mode,
    total,
    training_config,
    needs_best_weights,
    checkpoint_iteration,
):
    """Return an uploader for immutable, verified snapshots of this run."""
    is_mnist = experiment.startswith("mnist_")

    def kaggle_cli(arguments, timeout=1200):
        return subprocess.run(
            ["kaggle", "datasets", *arguments],
            env=backup_env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    def remote_verified(marker):
        status = kaggle_cli(["status", dataset_id], timeout=90)
        if status.returncode != 0 or not re.search(r"\bready\b", status.stdout, re.I):
            return False

        files = kaggle_cli(["files", dataset_id], timeout=90)

        return (
            files.returncode == 0
            and marker in files.stdout
            and "last_checkpoint.pth" in files.stdout
            and "config.yaml" in files.stdout
            and (not is_mnist or "validation_history.csv" in files.stdout)
            and (not needs_best_weights or "best_model.pth" in files.stdout)
        )

    def make_snapshot(iteration):
        """
        Copy a stable checkpoint snapshot.
        Never upload the checkpoint file while it is being modified.
        """
        stage = backup_root / f"snapshot_{iteration:06d}"
        stage.mkdir(parents=True, exist_ok=True)

        target = stage / "last_checkpoint.pth"

        for attempt in range(3):
            before = checkpoint.stat()
            shutil.copy2(checkpoint, target)
            after = checkpoint.stat()

            unchanged = (
                before.st_size == after.st_size
                and before.st_mtime_ns == after.st_mtime_ns
                and target.stat().st_size == before.st_size
            )

            if not unchanged:
                print("[BACKUP] Checkpoint changed during copy; retrying.", flush=True)
                time.sleep(3)
                continue

            try:
                snapshot_iteration = checkpoint_iteration(target)
            except Exception:
                time.sleep(3)
                continue

            if snapshot_iteration == iteration:
                break
        else:
            raise RuntimeError("Could not obtain a stable checkpoint snapshot")

        shutil.copy2(config_path, stage / "config.yaml")
        shutil.copy2(trainer, stage / "training_source.py")

        # Save best-validation weights when available.
        best_target = stage / "best_model.pth"
        best_files = sorted((run_dir / "weights").glob("*best_model*.pth"))

        if len(best_files) == 1:
            print("[BACKUP] Including best-validation model.", flush=True)
            shutil.copy2(best_files[0], best_target)

        best_iteration = None
        if needs_best_weights:
            state = torch.load(target, map_location="cpu", mmap=True, weights_only=False)
            best_iteration = state.get("best_iteration")
            del state
            if best_files and (
                best_files[0].stat().st_mtime_ns > before.st_mtime_ns
                or checkpoint.stat().st_mtime_ns != before.st_mtime_ns
            ):
                raise RuntimeError(
                    "Best weights or checkpoint advanced during snapshot. Retry at next backup."
                )
        marker = f"iteration_{iteration:06d}.txt"

        if (
            needs_best_weights
            and iteration >= training_config["eval_period"]["value"]
            and not best_target.is_file()
        ):
            raise FileNotFoundError("Missing best-validation weights for this snapshot")
        # Export only observations committed in this exact checkpoint snapshot.
        import csv

        snapshot = torch.load(target, map_location="cpu", mmap=True, weights_only=False)
        observations = snapshot.get("validation_history", {})
        del snapshot
        if observations:
            with (stage / "validation_history.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("iteration", "epoch", "val_auroc"))
                for step, (epoch, auroc) in sorted(observations.items()):
                    writer.writerow((step, epoch, auroc))
        (stage / marker).write_text(
            f"Experiment: {experiment}\n"
            f"Trainer: {mode}\n"
            f"Iteration: {iteration}\n"
            f"Total: {total}\n"
            f"Dataset: {dataset_id}\n"
            f"Resume file: last_checkpoint.pth\n"
            f"Training configuration: config.yaml\n"
            f"Best validation iteration: {best_iteration if best_iteration is not None else 'unrecorded'}\n"
            f"Best-validation weights: {best_target.name if best_target.exists() else 'unavailable'}\n"
        )

        dataset_slug = dataset_id.split("/", 1)[1]
        dataset_title = dataset_slug.replace("-", " ")
        if not (6 <= len(dataset_slug) <= 50 and 6 <= len(dataset_title) <= 50):
            raise ValueError(
                f"Kaggle dataset title or slug is outside the 6–50 character limit: {dataset_id}"
            )
        (stage / "dataset-metadata.json").write_text(
            json.dumps(
                {"title": dataset_title, "id": dataset_id, "licenses": [{"name": "unknown"}]}, indent=2
            )
        )

        return stage, marker

    def publish_checkpoint(iteration):
        """
        Upload a stable snapshot and attempt remote verification.
        Return (iteration, verified_boolean).
        Backup errors must not terminate model training.
        """

        stage = None

        try:
            print(f"\n[BACKUP] Starting: {iteration}/{total}", flush=True)

            marker = f"iteration_{iteration:06d}.txt"

            # Avoid a duplicate upload if this exact checkpoint
            # is already confirmed on the server.
            if remote_verified(marker):
                print(f"[BACKUP VERIFIED] Already published: {iteration}", flush=True)
                return iteration, True

            print("[BACKUP] Creating stable snapshot...", flush=True)

            stage, marker = make_snapshot(iteration)

            status = kaggle_cli(["status", dataset_id], timeout=90)

            if status.returncode == 0:
                command = ["version", "-p", str(stage), "-m", f"{experiment} iteration {iteration}"]
            else:
                command = ["create", "-p", str(stage)]

            print("[BACKUP] Sending files to Kaggle...", flush=True)

            result = kaggle_cli(command, timeout=1800)

            if result.returncode != 0:
                message = result.stdout[-1200:] + result.stderr[-1200:]
                print("[BACKUP ERROR] Upload failed:", message, flush=True)
                return iteration, False

            print("[BACKUP] Upload accepted; checking publication.", flush=True)

            # Short verification in the backup thread.
            # Training continues independently.
            for attempt in range(6):
                if remote_verified(marker):
                    print(f"[BACKUP VERIFIED] {iteration}/{total}", flush=True)
                    return iteration, True

                print(f"[BACKUP] Publication pending " f"({attempt + 1}/6)", flush=True)
                time.sleep(10)

            print(
                f"[BACKUP WARNING] Iteration {iteration} uploaded, " "but publication is NOT verified.",
                flush=True,
            )
            return iteration, False

        except Exception as exc:
            print(f"[BACKUP ERROR] Iteration {iteration}: {exc}", flush=True)
            return iteration, False

        finally:
            # Staging is temporary; the live checkpoint
            # stays untouched in run_dir.
            if stage is not None:
                shutil.rmtree(stage, ignore_errors=True)

    return publish_checkpoint
