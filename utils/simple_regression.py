import torch
from torch import nn

class SimpleRegressionModel(nn.Module):
    def __init__(self, in_channels: int = 1, num_pred_classes: int = 1, config=None) -> None:
        super().__init__()
        self.config = config
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.linear = nn.Linear(64, num_pred_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.squeeze(-1)
        out = self.linear(x)
        if self.config.task_type == 'regression':
            out = out.squeeze()
        return [], out
