"""Observe the existing SDS graph without transforming tensors or gradients."""

import json
import math
from contextlib import ExitStack, contextmanager
from functools import partial

import torch


class SDSTensorTrace:
    def __init__(self, step, view, clip_start, scale):
        self.step = step
        self.sequence = 0
        print(
            json.dumps(
                {
                    "event": "sds_trace_start",
                    "step": step,
                    "view": view,
                    "clip_start": clip_start,
                    "scaler": scale,
                }
            ),
            flush=True,
        )

    def observe(self, name, tensor, phase="forward"):
        row = {"event": "sds_tensor", "step": self.step, "phase": phase, "name": name}
        if tensor is None:
            row["state"] = "missing"
        elif tensor.numel() == 0:
            row["state"] = "empty"
        else:
            # Scalar reductions avoid a full-size finite mask on VAE activations.
            low, high = (x.item() for x in torch.aminmax(tensor.detach()))
            if not (math.isfinite(low) and math.isfinite(high)):
                state = "nonfinite"
            elif low == 0 and high == 0:
                state = "all_zero"
            else:
                state = "finite"
            row.update(
                state=state,
                minimum=low if math.isfinite(low) else str(low),
                maximum=high if math.isfinite(high) else str(high),
                shape=list(tensor.shape),
                dtype=str(tensor.dtype),
            )
        self.sequence += 1
        row["sequence"] = self.sequence
        print(json.dumps(row, allow_nan=False), flush=True)

    def watch(self, name, tensor):
        self.observe(name, tensor)
        if tensor.requires_grad:
            tensor.register_hook(partial(self.observe, name, phase="backward"))

    def _observe_vae_layer(self, name, _module, inputs, output):
        # During checkpoint replay, PyTorch can re-run the same layer.
        self.watch(f"vae.encoder.{name}.input", inputs[0])
        self.watch(f"vae.encoder.{name}.output", output)

    @contextmanager
    def vae_layers(self, encoder):
        with ExitStack() as stack:
            for name, layer in encoder.named_modules():
                if isinstance(
                    layer, (torch.nn.Conv3d, torch.nn.GroupNorm, torch.nn.SiLU)
                ):
                    handle = layer.register_forward_hook(
                        partial(self._observe_vae_layer, name)
                    )
                    stack.callback(handle.remove)
            yield
