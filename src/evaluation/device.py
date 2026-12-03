import torch


def select_eval_device(device_setting):
    if device_setting == "cpu":
        return torch.device("cpu")
    if device_setting == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raise ValueError('Set EVAL_DEVICE to "auto" or "cpu".')


def fresh_eval_blocker(settings, device):
    if settings.eval_mode == "reuse_only":
        return 'EVAL_MODE="reuse_only" only reads saved reports. Set it to "reuse_or_run" to test a checkpoint.'
    if device.type == "cpu" and not settings.allow_cpu_evaluation:
        return "CPU inference is disabled. Set ALLOW_CPU_EVALUATION=True or enable a GPU."
    return ""
