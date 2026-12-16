import torch
import torch.nn as nn
import torch.nn.functional as F


class EdgeLoss(nn.Module):
    def __init__(self):
        super().__init__()
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer('sx', sobel_x)
        self.register_buffer('sy', sobel_y)

    def _grad(self, x: torch.Tensor) -> torch.Tensor:
        outs = []
        for c in range(x.shape[1]):
            xc = x[:, c:c + 1]
            gx = F.conv2d(xc, self.sx, padding=1)
            gy = F.conv2d(xc, self.sy, padding=1)
            outs.append(torch.sqrt(gx * gx + gy * gy + 1e-6))
        return torch.cat(outs, dim=1)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.l1_loss(self._grad(pred), self._grad(target))
