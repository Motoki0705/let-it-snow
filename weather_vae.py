"""Bound the workspace of the frozen CogVideoX encoder convolutions."""

import torch
from torch.nn import functional as F


class StripedConv3d(torch.nn.Module):
    """Execute a padded layer in output-row bands with its exact input halo."""

    def __init__(self, conv, rows):
        super().__init__()
        if conv.padding != (0, 0, 0):
            raise ValueError(
                "CogVideoX supplies explicit padding above the convolution"
            )
        self.conv = conv
        self.rows = rows

    def forward(self, inputs):
        conv = self.conv
        if self.rows == 0:
            return conv(inputs)
        stride = conv.stride[1]
        span = 1 + conv.dilation[1] * (conv.kernel_size[1] - 1)
        rows = 1 + (inputs.shape[-2] - span) // stride
        if rows <= self.rows:
            return conv(inputs)
        bands = []
        for start in range(0, rows, self.rows):
            stop = min(start + self.rows, rows)
            part = inputs[..., start * stride : (stop - 1) * stride + span, :]
            bands.append(
                F.conv3d(
                    part.contiguous(),
                    conv.weight,
                    conv.bias,
                    conv.stride,
                    conv.padding,
                    conv.dilation,
                    conv.groups,
                )
            )
        return torch.cat(bands, dim=-2)


class LayoutConv3d(torch.nn.Module):
    """Select the cuDNN channel-last kernel at a single convolution boundary."""

    def __init__(self, conv):
        super().__init__()
        self.conv = conv
        self.use_channels_last = False

    def set_channels_last(self, enabled):
        if self.use_channels_last != enabled:
            memory_format = (
                torch.channels_last_3d if enabled else torch.contiguous_format
            )
            torch.nn.utils.convert_conv3d_weight_memory_format(self.conv, memory_format)
            self.use_channels_last = enabled

    def forward(self, inputs):
        output = self.conv(inputs)
        # Keep the following normalization, pooling and convolutions in the original layout.
        return output.contiguous() if self.use_channels_last else output
