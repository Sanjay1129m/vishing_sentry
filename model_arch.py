import torch
import torch.nn as nn

from dsp_extractor import prepare_acoustic_tensor  # noqa: F401 (re-exported for convenience)


class SEBlock(nn.Module):
    """Lightweight Squeeze-and-Excitation channel attention."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(4, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        squeezed = x.mean(dim=(-2, -1))
        scale = self.fc(squeezed).unsqueeze(-1).unsqueeze(-1)
        return x * scale


class DepthwiseSeparableSEBlock(nn.Module):
    """CPU-friendly depthwise-separable Conv block with SE channel attention."""

    def __init__(self, in_ch: int, out_ch: int, pool: tuple[int, int] | None = (2, 2)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.se = SEBlock(out_ch)
        self.pool = nn.MaxPool2d(pool) if pool is not None else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.se(self.net(x)))


class DistilledSpoofStudentCNN(nn.Module):
    """
    Compact frequency-aware student CNN tailored for edge CPU execution via ONNX Runtime.
    Preserves 4 frequency sub-bands and aggregates temporal mean + std statistics
    instead of destroying spectral location with global average pooling.
    Outputs raw logits: [bonafide_logit, deepfake_logit].
    """

    def __init__(self, in_channels: int = 3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # -> (16, 32, 50)
        )
        self.block1 = DepthwiseSeparableSEBlock(16, 32, pool=(2, 2))   # -> (32, 16, 25)
        self.block2 = DepthwiseSeparableSEBlock(32, 48, pool=(2, 2))   # -> (48, 8, 12)
        # Pools frequency 8 -> 4 while preserving temporal axis (ONNX-friendly!)
        self.freq_pool = nn.AvgPool2d(kernel_size=(2, 1), stride=(2, 1))  # -> (48, 4, 12)
        self.classifier = nn.Sequential(
            nn.Dropout(0.30),
            nn.Linear(48 * 4 * 2, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(64, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.freq_pool(x)
        # Temporal statistics pooling (mean + std) keeps frequency-band cues intact
        mean = x.mean(dim=-1)
        std = torch.sqrt(x.var(dim=-1, unbiased=False) + 1e-6)
        feat = torch.cat([mean, std], dim=1).flatten(1)
        return self.classifier(feat)


class TeacherSpoofCNN(nn.Module):
    """Wider frequency-aware teacher model (depthwise-separable SE-CNN) for fast CPU distillation."""

    def __init__(self, in_channels: int = 3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # -> (24, 32, 50)
        )
        self.block1 = DepthwiseSeparableSEBlock(24, 48, pool=(2, 2))  # -> (48, 16, 25)
        self.block2 = DepthwiseSeparableSEBlock(48, 72, pool=(2, 2))  # -> (72, 8, 12)
        self.block3 = DepthwiseSeparableSEBlock(72, 96, pool=None)    # -> (96, 8, 12)
        self.freq_pool = nn.AvgPool2d(kernel_size=(2, 1), stride=(2, 1))
        self.head = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(96 * 4 * 2, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(128, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.freq_pool(x)
        mean = x.mean(dim=-1)
        std = torch.sqrt(x.var(dim=-1, unbiased=False) + 1e-6)
        feat = torch.cat([mean, std], dim=1).flatten(1)
        return self.head(feat)
