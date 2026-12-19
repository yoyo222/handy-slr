"""CNN + TCN encoder that maps a window of hand landmarks to per-frame embeddings."""

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "weights.pt"


class SpatialExtractor(nn.Module):
    def __init__(self, input_channels: int, hidden_channels: int, output_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(input_channels, hidden_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(hidden_channels)
        self.conv3 = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(hidden_channels)
        self.conv4 = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(hidden_channels)
        self.conv5 = nn.Conv2d(hidden_channels, output_channels, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(output_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        return F.relu(self.bn5(self.conv5(x)))


class TemporalBlock(nn.Module):
    """Residual block of two dilated 1D convolutions."""

    def __init__(
        self, n_inputs: int, n_outputs: int, kernel_size: int, stride: int, dilation: int, padding: int
    ):
        super().__init__()
        self.conv1 = nn.Conv1d(
            n_inputs, n_outputs, kernel_size, stride=stride, padding=padding, dilation=dilation
        )
        self.bn1 = nn.BatchNorm1d(n_outputs)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv1d(
            n_outputs, n_outputs, kernel_size, stride=stride, padding=padding, dilation=dilation
        )
        self.bn2 = nn.BatchNorm1d(n_outputs)
        self.relu2 = nn.ReLU()
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()
        self.init_weights()

    def init_weights(self) -> None:
        self.conv1.weight.data.normal_(0, 0.01)
        self.conv2.weight.data.normal_(0, 0.01)
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0, 0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class TCNSignEmbedding(nn.Module):
    """(batch, frames, 42 landmarks, xyz) -> (batch, frames, embedding_dim)."""

    def __init__(
        self,
        embedding_dim: int = 256,
        num_landmarks: int = 42,
        input_channels: int = 3,
        input_frames: int = 30,
    ):
        super().__init__()
        self.spatial_extractor = SpatialExtractor(input_channels, 16, 32)
        self.dim_reduction = nn.Conv1d(32 * num_landmarks, embedding_dim, kernel_size=1)
        d = embedding_dim
        self.tcn = nn.Sequential(
            TemporalBlock(d, d, kernel_size=3, stride=1, dilation=1, padding=1),
            TemporalBlock(d, d, kernel_size=3, stride=1, dilation=1, padding=1),
            TemporalBlock(d, d, kernel_size=3, stride=1, dilation=1, padding=1),
            TemporalBlock(d, d, kernel_size=3, stride=1, dilation=2, padding=2),
        )
        # Learned during training; kept so released checkpoints load unchanged.
        self.threshold = nn.Parameter(torch.tensor(4.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, frames, landmarks, channels = x.size()
        x = x.permute(0, 1, 3, 2).contiguous().view(-1, channels, landmarks, 1)
        x = self.spatial_extractor(x)
        _, features, _, _ = x.size()
        x = x.view(batch_size, frames, features, landmarks).permute(0, 2, 3, 1)
        x = x.contiguous().view(batch_size, -1, frames)
        x = self.dim_reduction(x)
        x = self.tcn(x)
        return x.permute(0, 2, 1).contiguous()


def load_encoder(path: str | Path = DEFAULT_WEIGHTS, device: str | torch.device = "cpu") -> TCNSignEmbedding:
    model = TCNSignEmbedding().to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model
