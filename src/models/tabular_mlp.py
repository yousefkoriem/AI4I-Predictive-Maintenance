"""PyTorch model definitions."""
import torch.nn as nn


class TabularMLP(nn.Module):
    """MLP split into a reusable `backbone` and a task-specific `head`."""

    def __init__(self, in_dim, hidden_dims=(64, 32), dropout=0.2, out_dim=1):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, hidden_dims[0]),
            nn.BatchNorm1d(hidden_dims[0]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.BatchNorm1d(hidden_dims[1]),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Linear(hidden_dims[1], out_dim)

    def forward(self, x):
        return self.head(self.backbone(x))
