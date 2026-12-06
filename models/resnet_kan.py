from torch import nn

from .kan_layer import KANLinear
from .resnet_backbone import ResNet18Backbone


class ResNetKAN(nn.Module):
    """MNIST ResNet18 with learnable spline functions on every KAN edge."""

    def __init__(self, hidden_dim=16, grid_size=5, spline_order=3):
        super().__init__()
        self.backbone = ResNet18Backbone()
        self.classifier = nn.Sequential(
            KANLinear(self.backbone.output_dim, hidden_dim, grid_size, spline_order),
            KANLinear(hidden_dim, 10, grid_size, spline_order),
        )

    def forward(self, x):
        return self.classifier(self.backbone(x))
