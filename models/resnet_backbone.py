"""MNIST-adapted ResNet18 feature extractor."""

from torch import nn
from torchvision.models import resnet18


class ResNet18Backbone(nn.Module):
    """A from-scratch ResNet18 returning one 512-dimensional feature vector."""

    output_dim = 512

    def __init__(self):
        super().__init__()
        network = resnet18(weights=None)
        network.conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1, bias=False)
        network.maxpool = nn.Identity()
        network.fc = nn.Identity()
        self.network = network

    def forward(self, x):
        return self.network(x)
