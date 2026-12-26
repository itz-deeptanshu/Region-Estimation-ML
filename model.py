import torch.nn as nn

class Head(nn.Module):
    def __init__(self, n_classes, hidden = 512, dropout = 0.3):
        super().__init__()
        if hidden:
            self.net = nn.Sequential(
                nn.Linear(512, hidden), nn.GELU(),
                nn.Dropout(dropout), nn.Linear(hidden, n_classes))
        else:
            self.net = nn.Linear(512, n_classes)

    def forward(self, x):
        return self.net(x * 512 ** 0.5)