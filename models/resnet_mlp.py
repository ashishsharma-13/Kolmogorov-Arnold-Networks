from torch import nn

from .resnet_backbone import ResNet18Backbone


class ResNetMLP(nn.Module):
    """MNIST ResNet18 with a configurable MLP classification head."""

    def __init__(self, hidden_dim=256, dropout=0.2):
        super().__init__()
        self.backbone = ResNet18Backbone()
        self.classifier = nn.Sequential(
            nn.Linear(self.backbone.output_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 10),
        )

    def forward(self, x):
        return self.classifier(self.backbone(x))
