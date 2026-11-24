from torch import nn
from neuralop.models import FNO


class Pactcs30FNO(nn.Module):
    """
    Standard 2D FNO wrapper for pactcs30 data using neuralop.models.FNO.
    Uses 2-layer inverted-bottleneck ChannelMLPs for lifting and projection.

    Args:
        start_channels (int): Input channels (data variables + metadata encodings).
        end_channels (int): Output channels (predicted data variables).
        hidden_channels (int): Hidden channel width inside the Fourier layers.
        modes (int): Number of Fourier modes kept along each spatial dimension.
        layers (int): Number of FNO blocks.
        norm (str | None): Normalization inside FNO blocks (default: "instance_norm").
        positional_embedding (str | None): Defaults to None since encodings are already
            included in start_channels. Set to "grid" to append normalized (x, y) coords.
        domain_padding (float | None): Fractional padding (e.g. 0.1) to reduce FFT
            wrap-around artifacts on non-periodic domains.
    """

    def __init__(
        self,
        start_channels: int,
        end_channels: int,
        hidden_channels: int,
        modes: int,
        layers: int,
        norm: str | None = "instance_norm",
        positional_embedding: str | None = None,
        domain_padding: float | None = None,
    ):
        super().__init__()
        self.fno = FNO(
            n_modes=(modes, modes),
            in_channels=start_channels,
            out_channels=end_channels,
            hidden_channels=hidden_channels,
            n_layers=layers,
            lifting_channel_ratio=2,
            projection_channel_ratio=2,
            norm=norm,
            positional_embedding=positional_embedding,
            domain_padding=domain_padding,
        )

    def forward(self, x):
        return self.fno(x)