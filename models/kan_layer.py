"""Small, self-contained B-spline KAN layer.

For an input x_i and output y_j, KAN uses a learnable univariate function
phi_{j,i}(x_i) on every edge and sums the edge contributions:
    y_j = sum_i phi_{j,i}(x_i)
Here phi is a learnable B-spline expansion plus a configurable base function.
"""

import torch
from torch import nn
from torch.nn import functional as F


class KANLinear(nn.Module):
    def __init__(
        self, in_features, out_features, grid_size=5, spline_order=3,
        base_activation=nn.SiLU, grid_range=(-1.0, 1.0)
    ):
        super().__init__()
        if grid_size < 2 or spline_order < 1:
            raise ValueError("grid_size must be >=2 and spline_order >=1")
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order
        self.base_activation = base_activation()

        step = (grid_range[1] - grid_range[0]) / grid_size
        knots = torch.arange(
            -spline_order, grid_size + spline_order + 1, dtype=torch.float32
        ) * step + grid_range[0]
        self.register_buffer("knots", knots)
        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.spline_weight = nn.Parameter(
            torch.empty(out_features, in_features, grid_size + spline_order)
        )
        self.base_bias = nn.Parameter(torch.zeros(out_features))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.base_weight, a=5**0.5)
        nn.init.normal_(self.spline_weight, mean=0.0, std=0.05)

    def _basis(self, x):
        """Cox-de Boor recursion; output shape [batch, in_features, basis]."""
        # tanh keeps arbitrary CNN features inside the configured spline domain.
        x = torch.tanh(x)
        knots = self.knots.to(dtype=x.dtype, device=x.device)
        basis = ((x.unsqueeze(-1) >= knots[:-1]) &
                 (x.unsqueeze(-1) < knots[1:])).to(x.dtype)
        for degree in range(1, self.spline_order + 1):
            left_den = knots[degree:-1] - knots[:-(degree + 1)]
            right_den = knots[degree + 1:] - knots[1:-degree]
            left = (x.unsqueeze(-1) - knots[:-(degree + 1)]) / left_den
            right = (knots[degree + 1:] - x.unsqueeze(-1)) / right_den
            basis = left * basis[..., :-1] + right * basis[..., 1:]
        return basis

    def forward(self, x):
        if x.ndim != 2 or x.shape[1] != self.in_features:
            raise ValueError(f"expected [batch, {self.in_features}], got {tuple(x.shape)}")
        basis = self._basis(x)
        spline = torch.einsum("bik,oik->bo", basis, self.spline_weight)
        base = F.linear(self.base_activation(x), self.base_weight, self.base_bias)
        return base + spline

    @torch.no_grad()
    def edge_function(self, input_index, output_index, points=None):
        """Evaluate one learned edge function for interpretability plots."""
        if points is None:
            points = torch.linspace(-1, 1, 200, device=self.knots.device)
        x = torch.zeros(points.numel(), self.in_features, device=points.device)
        x[:, input_index] = points
        basis = self._basis(x)[:, input_index]
        spline = basis @ self.spline_weight[output_index, input_index]
        base = self.base_weight[output_index, input_index] * self.base_activation(
            points
        )
        return points.detach().cpu(), (base + spline).detach().cpu()
