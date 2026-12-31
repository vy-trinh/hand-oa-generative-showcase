"""ResNets for one-channel crops, written out so that the published ImageNet weights load key for key.

The layer names and shapes are those of ``torchvision.models.resnet18``,
``resnet34`` and ``resnet50``. The weights files distributed for them
(for example ``resnet18-f37072fd.pth``, ImageNet-1k) can therefore be loaded
with ``strict=True``, and the training environment needs no torchvision.
``tests/test_record.py`` compares these networks with torchvision's own when
torchvision is installed.

Crops arrive as one channel in [-1, 1] (see ``data.preprocess``). The wrapper
maps them to [0, 1], repeats the channel three times and applies the ImageNet
mean and standard deviation: the input the published weights were trained on.
Nothing is cropped or resized here.

Unlike the small network in ``models.py`` this one uses BatchNorm, because the
published weights do. In training mode the activations of a crop then depend
on the other crops of its batch.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from torch import nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# The eight characters before ".pth" are the first eight of the file's SHA-256 (torchvision's convention).
RESNET18_IMAGENET_URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"


class WeightsError(RuntimeError):
    """A pretrained-weights file is missing, is not the file that was recorded, or does not fit the network."""


class _BasicBlock(nn.Module):
    """Two 3x3 convolutions with a residual connection (the block of ResNet-18 and ResNet-34)."""

    def __init__(self, c_in: int, c_out: int, stride: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.downsample = None
        if stride != 1 or c_in != c_out:
            self.downsample = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class _Bottleneck(nn.Module):
    """1x1, 3x3, 1x1 convolutions with a residual connection (the block of ResNet-50). The 3x3 carries the stride."""

    def __init__(self, c_in: int, width: int, stride: int) -> None:
        super().__init__()
        c_out = width * 4
        self.conv1 = nn.Conv2d(c_in, width, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(width)
        self.conv3 = nn.Conv2d(width, c_out, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(c_out)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = None
        if stride != 1 or c_in != c_out:
            self.downsample = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return self.relu(out + identity)


# name -> (block, blocks per stage, features before the head)
ARCHITECTURES = {"resnet18": ("basic", (2, 2, 2, 2), 512), "resnet34": ("basic", (3, 4, 6, 3), 512),
                 "resnet50": ("bottleneck", (3, 4, 6, 3), 2048)}


class ResNet(nn.Module):
    """ResNet-18/34/50 for three-channel images, with torchvision's parameter names and its initialisation."""

    def __init__(self, arch: str = "resnet18", num_classes: int = 1000) -> None:
        super().__init__()
        if arch not in ARCHITECTURES:
            raise ValueError(f"unknown architecture: {arch}")
        block, layers, self.features = ARCHITECTURES[arch]
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        current, stages = 64, []
        for i, (width, count) in enumerate(zip((64, 128, 256, 512), layers)):
            blocks = []
            for j in range(count):
                stride = 2 if (j == 0 and i > 0) else 1
                if block == "basic":
                    blocks.append(_BasicBlock(current, width, stride))
                    current = width
                else:
                    blocks.append(_Bottleneck(current, width, stride))
                    current = width * 4
            stages.append(nn.Sequential(*blocks))
        self.layer1, self.layer2, self.layer3, self.layer4 = stages
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(self.features, num_classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1.0)
                nn.init.constant_(module.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return self.fc(torch.flatten(self.avgpool(x), 1))


class ResNet18(ResNet):
    """ResNet-18, the network of the pilot recipes."""

    def __init__(self, num_classes: int = 1000) -> None:
        super().__init__("resnet18", num_classes)


class ImageNetClassifier(nn.Module):
    """A ResNet behind the input mapping that the ImageNet weights expect, with a new head of ``outputs`` scores.

    ``pretrained_state`` is the published state dictionary (1,000-class head
    included). It is loaded strictly, so a file for another network is refused,
    and only then is the head replaced by a freshly initialised one. Without
    it the whole network keeps its random initialisation.
    """

    def __init__(self, outputs: int = 5, pretrained_state: dict | None = None, arch: str = "resnet18") -> None:
        super().__init__()
        self.backbone = ResNet(arch)
        if pretrained_state is not None:
            try:
                self.backbone.load_state_dict(pretrained_state, strict=True)
            except RuntimeError as exc:
                raise WeightsError(f"the pretrained weights do not fit {arch}: {exc}") from exc
        self.backbone.fc = nn.Linear(self.backbone.features, outputs)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def prepare(self, x: torch.Tensor) -> torch.Tensor:
        """(N, 1, S, S) in [-1, 1] -> (N, 3, S, S), ImageNet-normalised. Same size, same pixels."""
        if x.shape[1] != 1:
            raise ValueError("expected one-channel crops")
        x = ((x + 1.0) / 2.0).expand(-1, 3, -1, -1)
        return ((x - self.mean) / self.std).contiguous(memory_format=torch.channels_last)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(self.prepare(x))


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_imagenet_state(path: str | Path, expected_sha256: str) -> tuple[dict, str]:
    """Read a pretrained state dictionary, but only if the file has the SHA-256 the configuration records.

    The digest is compared before the file is unpickled, and the file is read
    with ``weights_only=True`` so that it can hold tensors and nothing else.
    """
    path = Path(path)
    if not path.is_file():
        raise WeightsError(f"pretrained weights not found: {path}")
    if not expected_sha256:
        raise WeightsError("record.weights_sha256 is empty: the weights file must be pinned by its SHA-256")
    digest = file_sha256(path)
    if digest != str(expected_sha256).lower():
        raise WeightsError(f"{path} has SHA-256 {digest}, but the configuration records {expected_sha256}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise WeightsError(f"{path} does not hold a state dictionary")
    return state, digest
