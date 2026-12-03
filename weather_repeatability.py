"""Capture matching samples from independent fixed-weather SDS processes."""

from hashlib import sha256
from pathlib import Path
from time import monotonic
import json
import os
import resource

import torch

from guidance.fixed_weather import FixedWeatherGuidance
from weather_io import atomic_write
from weather_state import restore_rng, rng_state


def tensor_digest(tensor):
    data = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
    return sha256(data).hexdigest()


class MeasuredGuidance(FixedWeatherGuidance):
    def _compute_sds_grad(self, latents, v_pred, noise, t):
        self.trial = {
            "latent": latents.detach().cpu(),
            "noise_sha256": tensor_digest(noise),
            "timestep": t.tolist(),
        }
        return super()._compute_sds_grad(latents, v_pred, noise, t)


def frozen_video(path, key, render):
    if path.exists():
        stored = torch.load(path, map_location="cpu", weights_only=True)
        if stored["key"] != key:
            raise ValueError("Repeatability clip belongs to a different input")
    else:
        stored = {"key": key, "video": render().cpu(), "rng": rng_state()}
        atomic_write(path, lambda handle: torch.save(stored, handle))
    restore_rng(stored["rng"])
    return stored["video"].to("cuda")


def measure(guidance, video, scaler, step, output, inputs, strategy, deterministic):
    input_hash = tensor_digest(video)
    rng_hash = tensor_digest(torch.cuda.get_rng_state())
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    started = monotonic()
    scalars = {}
    tensors = {}
    try:
        loss, grad = guidance.pixel_gradient(video, scaler, step)
        tensors["gradient"] = grad.cpu()
        trial = guidance.trial
        tensors["latent"] = trial.pop("latent")
        scalars = {**trial, "status": "ok", "loss": loss.item()}
    except RuntimeError as error:
        if (
            not deterministic
            or "does not have a deterministic implementation" not in str(error)
        ):
            raise
        scalars = {"status": "determinism_unavailable", "error": str(error)}
    report = {
        "event": "sds_repeatability_trial",
        "label": Path(output).stem,
        "inputs": {**inputs, "rgb_sha256": input_hash, "cuda_rng_sha256": rng_hash},
        "strategy": strategy,
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "torch_version": str(torch.__version__),
        "cudnn_version": torch.backends.cudnn.version(),
        "seconds": monotonic() - started,
        "torch_allocated_bytes": torch.cuda.max_memory_allocated(),
        "torch_reserved_bytes": torch.cuda.max_memory_reserved(),
        "rss_peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        **scalars,
    }
    atomic_write(
        output, lambda handle: torch.save({"report": report, **tensors}, handle)
    )
    print(json.dumps(report, allow_nan=False), flush=True)
