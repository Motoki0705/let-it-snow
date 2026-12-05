"""Persistent RNG, optimizer and timestep schedule for the fixed weather run."""

import random

import numpy as np
import torch

from weather_io import atomic_write


UPDATES = 1000
BASE_LR = 1e-4


def static_fit_plan(dataset, optimizer, pipeline):
    return {
        "schema": "fixed_weather_static_fit_v1",
        "dataset": vars(dataset),
        "optimization": vars(optimizer),
        "pipeline": vars(pipeline),
    }


def read_static_checkpoint(path, plan, last_iteration, map_location=None):
    # Upstream 3DGS stores the xyz learning rate and spatial scale as float64.
    scalar_globals = [np.core.multiarray.scalar, np.dtype, type(np.dtype(np.float64))]
    with torch.serialization.safe_globals(scalar_globals):
        saved = torch.load(path, map_location=map_location, weights_only=True)
    if not isinstance(saved, dict) or saved.get("plan") != plan:
        raise ValueError("Static continuation does not match the fit recipe")
    if (
        not 0
        < saved["iteration"]
        < last_iteration
        <= plan["optimization"]["iterations"]
    ):
        raise ValueError(
            "Static continuation must advance towards the original schedule"
        )
    return saved


def diffusion_upper_step(update):
    return 980 - (240 * (update - 1)) // (UPDATES - 1)


def amp_step(scaler, optimizer, scheduler):
    before = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    after = scaler.get_scale()
    # Upstream advances the schedule on an attempted step, including a skip.
    scheduler.step()
    return before, after, after < before


def rng_state():
    kind, data, position, have_gaussian, cached_gaussian = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (kind, data.tolist(), position, have_gaussian, cached_gaussian),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all(),
    }


def restore_rng(state):
    kind, data, position, have_gaussian, cached_gaussian = state["numpy"]
    np.random.set_state(
        (
            kind,
            np.asarray(data, dtype=np.uint32),
            position,
            have_gaussian,
            cached_gaussian,
        )
    )
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def read_checkpoint(path, plan, model, optimizer, scheduler, scaler):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt.get("schema") != "fixed_weather_sds_v1" or ckpt["plan"] != plan:
        raise ValueError("SDS checkpoint belongs to a different frozen run")
    step = ckpt["step"]
    if not 1 <= step <= UPDATES or ckpt["noise_max"] != diffusion_upper_step(step):
        raise ValueError("Invalid checkpoint update or timestep schedule")
    model.load_state_dict(ckpt["moving_state"], strict=True)
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    scaler.load_state_dict(ckpt["scaler"])
    restore_rng(ckpt["rng"])
    return step + 1


def save_checkpoint(path, model, optimizer, scheduler, scaler, plan, step):
    state = {
        "schema": "fixed_weather_sds_v1",
        "plan": plan,
        "step": step,
        "moving_state": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "rng": rng_state(),
        "noise_max": diffusion_upper_step(step),
    }
    atomic_write(path, lambda h: torch.save(state, h))
