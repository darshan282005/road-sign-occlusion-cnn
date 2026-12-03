"""Dataset wrapper that adds synthetic occlusion and an occlusion label."""
from __future__ import annotations

import random
from typing import Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from occlusion import SignOccluder

# Approximate GTSRB channel statistics.
MEAN, STD = (0.34, 0.31, 0.32), (0.27, 0.26, 0.27)


class OccludedSignDataset(Dataset):
    """Yields (image, class_id, is_occluded, coverage).

    Training: occlusion is re-sampled every epoch from the global RNG
    (stochastic augmentation). Evaluation: occlusion is a deterministic
    function of the sample index, so metrics are reproducible.
    """

    def __init__(
        self,
        base: Dataset,
        train: bool,
        occlusion_prob: float = 0.5,
        image_size: int = 48,
        seed: int = 0,
        occluder: Optional[SignOccluder] = None,
    ):
        self.base, self.train = base, train
        self.occlusion_prob, self.image_size, self.seed = occlusion_prob, image_size, seed
        self.occluder = occluder or SignOccluder()
        self.resize = T.Resize((image_size, image_size))
        # Photometric / geometric jitter is applied to the CLEAN sign so the
        # occluder always stays crisp, like a real-world obstruction.
        self.augment = T.Compose([
            T.RandomAffine(degrees=10, translate=(0.08, 0.08), scale=(0.9, 1.1)),
            T.ColorJitter(brightness=0.3, contrast=0.3),
        ]) if train else None
        self.to_tensor = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, float, float]:
        image, label = self.base[idx]
        image = self.resize(image.convert("RGB"))
        if self.augment is not None:
            image = self.augment(image)

        rng = random if self.train else random.Random(self.seed + idx)
        occluded, coverage = rng.random() < self.occlusion_prob, 0.0
        if occluded:
            image, coverage = self.occluder(image, rng)
        return self.to_tensor(image), int(label), float(occluded), float(coverage)


def denormalise(x: torch.Tensor) -> torch.Tensor:
    """Inverse of the normalisation, for visualisation."""
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    return (x * std + mean).clamp(0, 1)
