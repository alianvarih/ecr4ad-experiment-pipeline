"""Train the configured reconstruction model and checkpoint after each epoch."""

import csv
import os
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
import yaml
import wandb
from src.pipeline.paths import enable_original_imports

enable_original_imports()
from networks.dinov1.utils import trunc_normal_
from optimizers import StableAdamW
from utils import seed_everything, WarmCosineScheduler
from losses import global_cosine_hm_percent
from src.models.factory import build_model
from src.evaluation.metrics import validation_scores, f1_score_max
from sklearn.metrics import roc_auc_score, average_precision_score


def seed_worker(worker_id):
    np.random.seed((int(np.random.get_state()[1][0]) + worker_id) % 2**32)


def data_loaders(cfg, device):
    if cfg["dataset"] == "MNIST":
        from src.data.mnist import load_mnist_training_sets

        training, calibration, monitor = load_mnist_training_sets(
            cfg["data_root"], cfg["split_seed"], cfg["backbone"]
        )
    else:
        from dataloader.camelyon16_bmad import Camelyon16BMAD

        training = Camelyon16BMAD(cfg["data_root"], "train", cfg["image_size"])
        monitor = Camelyon16BMAD(cfg["data_root"], "valid", cfg["image_size"])
        calibration = monitor
    loader_args = dict(num_workers=2 if device.type == "cuda" else 0, pin_memory=device.type == "cuda")
    train = DataLoader(
        training,
        batch_size=cfg["batch_size"],
        shuffle=True,
        drop_last=True,
        worker_init_fn=seed_worker,
        **loader_args,
    )
    validate = DataLoader(monitor, batch_size=16, **loader_args)
    calibrate = (
        validate if calibration is monitor else DataLoader(calibration, batch_size=16, **loader_args)
    )
    return train, calibrate, validate


def write_history(folder, history):
    if not history:
        return
    path = folder / "validation_history.csv"
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("iteration", "epoch", "val_auroc"))
        for step, (epoch, auroc) in sorted(history.items()):
            writer.writerow((step, epoch, auroc))
    tmp.replace(path)


def train():
    cfg = {
        key: entry["value"]
        for key, entry in yaml.safe_load(Path(os.environ["ECR4AD_CONFIG"]).read_text()).items()
    }
    if cfg["loss_func"] != "hm_percent":
        raise ValueError("This trainer implements the hm_percent loss.")
    wandb.init(project="path_ad", config=cfg, mode=os.environ.get("WANDB_MODE", "offline"))
    seed_everything(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, calibration_loader, monitor_loader = data_loaders(cfg, device)
    weight_key = {"conch": "CONCH", "clip_vit_b16": "CLIP", "dinov2reg_vit_small_14": "DINOV2"}[
        cfg["backbone"]
    ]
    model = build_model(cfg, os.environ[f"ECR4AD_{weight_key}_WEIGHTS"]).to(device)
    trainable = nn.ModuleList([model.bottleneck, model.decoder])
    for module in trainable.modules():
        if isinstance(module, nn.Linear):
            trunc_normal_(module.weight, std=0.01, a=-0.03, b=0.03)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.zeros_(module.bias)
            nn.init.ones_(module.weight)
    if cfg["enable_ecr"]:
        for module in (model.film_in, model.film_dec):
            if next(module.parameters()).requires_grad:
                trainable.append(module)
    optimizer = StableAdamW(
        [{"params": trainable.parameters()}],
        lr=cfg["learning_rate"],
        betas=(0.9, 0.999),
        weight_decay=1e-4,
        amsgrad=True,
        eps=1e-10,
    )
    total = cfg["total_iters"]
    scheduler = WarmCosineScheduler(
        optimizer,
        base_value=cfg["learning_rate"],
        final_value=2e-5,
        total_iters=total,
        warmup_iters=min(100, total - 1),
    )
    folder = Path(cfg["save_path"])
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / "last_checkpoint.pth"
    best_path = folder / "weights" / f"{cfg['dataset']}_{cfg['backbone']}_best_model_patch_train.pth"
    run_id = os.environ["ECR4AD_EXPERIMENT_ID"]
    iteration, epoch, best, best_step, history = 0, 0, float("-inf"), None, {}
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if state["total_iters"] != total or state.get("experiment_id") not in (None, run_id):
            raise ValueError("Checkpoint run ID or training budget differs.")
        if state.get("configuration_sha256") != cfg.get("configuration_sha256"):
            raise ValueError("Checkpoint configuration or MNIST split differs.")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        iteration, epoch, best = state["iteration"], state["next_epoch"], state["max_auroc"]
        best_step = state.get("best_iteration")
        history = {
            int(k): v for k, v in state.get("validation_history", {}).items() if int(k) <= iteration
        }
        write_history(folder, history)
        torch.set_rng_state(state["torch_rng"])
        np.random.set_state(state["numpy_rng"])
        random.setstate(state["python_rng"])
        if device.type == "cuda" and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        del state
    encoder = model.visual_encoder if hasattr(model, "visual_encoder") else model.encoder
    while iteration < total:
        model.train()
        encoder.eval()
        epoch_losses = []
        for images, _, _ in train_loader:
            targets, reconstructions = model(images.to(device))
            loss = global_cosine_hm_percent(
                targets, reconstructions, p=min(0.9 * iteration / 1000, 0.9), factor=0.1
            )
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(trainable.parameters(), max_norm=0.1)
            optimizer.step()
            scheduler.step()
            iteration += 1
            epoch_losses.append(loss.item())
            if iteration % cfg["eval_period"] == 0:
                cal_labels, cal_scores = validation_scores(model, calibration_loader, device)
                cutoff = np.percentile(cal_scores[cal_labels == 0], 95)
                labels, scores = validation_scores(model, monitor_loader, device)
                auroc = float(roc_auc_score(labels, scores))
                history[iteration] = (iteration / len(train_loader), auroc)
                if auroc > best:
                    best, best_step = auroc, iteration
                    best_path.parent.mkdir(exist_ok=True)
                    torch.save(model.state_dict(), best_path.with_suffix(".tmp"))
                    best_path.with_suffix(".tmp").replace(best_path)
                write_history(folder, history)
                wandb.log(
                    dict(
                        auroc=auroc,
                        max_auroc=best,
                        ap=average_precision_score(labels, scores),
                        f1=f1_score_max(labels, scores),
                        validation_cutoff=float(cutoff),
                    )
                )
                print(f"Validation AUROC {auroc:.4f} at iteration {iteration}", flush=True)
                model.train()
                encoder.eval()
            if iteration == total:
                break
        epoch += 1
        state = dict(
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),
            iteration=iteration,
            next_epoch=epoch,
            max_auroc=best,
            best_iteration=best_step,
            validation_history=history,
            total_iters=total,
            experiment_id=run_id,
            torch_rng=torch.get_rng_state(),
            numpy_rng=np.random.get_state(),
            python_rng=random.getstate(),
            cuda_rng=torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
        )
        if "configuration_sha256" in cfg:
            state["configuration_sha256"] = cfg["configuration_sha256"]
        torch.save(state, checkpoint.with_suffix(".tmp"))
        checkpoint.with_suffix(".tmp").replace(checkpoint)
        print(
            f"Epoch {epoch}, iteration {iteration}/{total}, loss {np.mean(epoch_losses):.4f}", flush=True
        )
    wandb.finish()


if __name__ == "__main__":
    train()
