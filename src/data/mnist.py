import numpy as np
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.datasets import MNIST

NORMAL_MAX_DIGIT = 4
TRAIN_NORMALS = 27500
CALIBRATION_NORMALS = 3000
TEST_NORMALS = 5139
TEST_SIZE = 10000
OFFICIAL_TRAIN_SIZE = 60000
IMAGE_SIZE = 224
NORMALIZATION = {
    "clip_vit_b16": ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
    "dinov2reg_vit_small_14": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
}


def validate_official_split(train, test):
    if len(train) != OFFICIAL_TRAIN_SIZE or len(test) != TEST_SIZE:
        raise ValueError("Expected the official 60,000/10,000 MNIST splits.")
    if np.count_nonzero(np.asarray(test.targets) <= NORMAL_MAX_DIGIT) != TEST_NORMALS:
        raise ValueError("Expected 5,139 normal digits in the official MNIST test split.")


def mnist_transform(backbone):
    if backbone not in NORMALIZATION:
        raise ValueError(f"Unsupported MNIST backbone: {backbone}")
    mean, std = NORMALIZATION[backbone]
    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize(
                (IMAGE_SIZE, IMAGE_SIZE), interpolation=transforms.InterpolationMode.BICUBIC
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


class MNISTAnomalyDataset(Dataset):
    """Return (preprocessed image, binary anomaly label, original digit)."""

    def __init__(self, source, indices, backbone="dinov2reg_vit_small_14"):
        self.source = source
        self.indices = indices
        self.transform = mnist_transform(backbone)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        image, digit = self.source[int(self.indices[index])]
        return self.transform(image), int(digit > NORMAL_MAX_DIGIT), digit


def build_mnist_splits(source, seed, backbone="dinov2reg_vit_small_14"):
    labels = np.asarray(source.targets)
    normal = np.flatnonzero(labels <= NORMAL_MAX_DIGIT)
    abnormal = np.flatnonzero(labels > NORMAL_MAX_DIGIT)
    calibration_end = TRAIN_NORMALS + CALIBRATION_NORMALS
    if len(normal) <= calibration_end:
        raise ValueError("No spare normal MNIST examples for monitoring.")
    rng = np.random.default_rng(seed)
    order = rng.permutation(normal)
    monitor_normal = order[calibration_end:]
    monitor_abnormal = rng.choice(abnormal, size=len(monitor_normal), replace=False)
    monitor = np.concatenate((monitor_normal, monitor_abnormal))
    return tuple(
        MNISTAnomalyDataset(source, indices, backbone)
        for indices in (order[:TRAIN_NORMALS], order[TRAIN_NORMALS:calibration_end], monitor)
    )


def load_mnist_training_sets(root, seed, backbone="dinov2reg_vit_small_14"):
    return build_mnist_splits(MNIST(root, train=True, download=False), seed, backbone)
