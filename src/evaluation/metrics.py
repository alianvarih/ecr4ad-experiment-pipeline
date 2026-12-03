import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import precision_recall_curve
from utils import get_gaussian_kernel


def f1_score_max(labels, scores):
    precision, recall, _ = precision_recall_curve(labels, scores)
    total = precision[:-1] + recall[:-1]
    return np.divide(
        2 * precision[:-1] * recall[:-1], total, out=np.zeros_like(total), where=total > 0
    ).max()


def cal_anomaly_maps(fs_list, ft_list, out_size=224):
    if not isinstance(out_size, tuple):
        out_size = (out_size, out_size)

    a_map_list = []
    for i in range(len(ft_list)):
        fs = fs_list[i]
        ft = ft_list[i]
        a_map = 1 - F.cosine_similarity(fs, ft)
        a_map = torch.unsqueeze(a_map, dim=1)
        a_map = F.interpolate(a_map, size=out_size, mode="bilinear", align_corners=True)
        a_map_list.append(a_map)
    anomaly_map = torch.cat(a_map_list, dim=1).mean(dim=1, keepdim=True)
    return anomaly_map, a_map_list


def score_images(model, images, gaussian, fraction=0.01):
    encoder, decoder = model(images)
    maps, _ = cal_anomaly_maps(encoder, decoder, images.shape[-1])
    maps = gaussian(maps).squeeze(1)
    pixels = maps.flatten(1)
    count = max(1, int(pixels.shape[1] * fraction))
    scores = pixels.topk(count, dim=1).values.mean(dim=1)
    if not torch.isfinite(scores).all():
        raise ValueError("Model returned non-finite anomaly scores.")
    return scores, maps


@torch.inference_mode()
def validation_scores(model, loader, device):
    model.eval()
    gaussian = get_gaussian_kernel(kernel_size=5, sigma=4).to(device)
    labels, scores = [], []
    for images, target, _ in loader:
        batch_scores, _ = score_images(model, images.to(device), gaussian)
        labels.append(target.cpu())
        scores.append(batch_scores.cpu())
    return torch.cat(labels).numpy(), torch.cat(scores).numpy()
