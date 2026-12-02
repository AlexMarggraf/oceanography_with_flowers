import logging
import sys
import torch
from torch import nn


class RealTimeStreamHandler(logging.StreamHandler):
    def __init__(self, stream=None):
        super().__init__(stream=stream or sys.stdout)

    def emit(self, record):
        super().emit(record)
        self.flush()


class NRMSE(nn.Module):
    def __init__(
        self,
        reduce_dims=-1,
        eps=1.0e-6
    ):
        super().__init__()

        self.reduce_dims = reduce_dims
        self.eps = eps
        self.name = "nrmse"

    def get_name(self):
        return self.name

    def forward(self, pred, label):
        y_max = torch.amax(label, self.reduce_dims)
        y_min = torch.amin(label, self.reduce_dims)

        mse = torch.mean((pred - label) ** 2, dim=self.reduce_dims)
        rmse = torch.sqrt(mse)
        nrmse = rmse / (y_max - y_min + self.eps)

        return torch.mean(nrmse)


class VRMSE(nn.Module):
    def __init__(
        self,
        reduce_dims=-1,
        eps=1.0e-6
    ):
        super().__init__()

        self.reduce_dims = reduce_dims
        self.eps = eps
        self.name = "vrmse"

    def get_name(self):
        return self.name

    def forward(self, pred, label):
        var = torch.var(label, dim=self.reduce_dims, unbiased=False)

        mse = torch.mean((pred - label) ** 2, dim=self.reduce_dims)
        vrmse = torch.sqrt(mse / (var + self.eps))

        return torch.mean(vrmse)
