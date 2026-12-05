"""Physics-guided Video-SDS for fixed-background rain and fog."""

from argparse import ArgumentParser
from pathlib import Path
import json
import random
import resource
from time import monotonic

import numpy as np
import torch

from effects import fixed_effect
from guidance.fixed_weather import FixedWeatherGuidance
from weather_camera import linear_to_srgb, read_views
from weather_diagnostics import SDSTensorTrace
from weather_io import fixed_config, MODEL_ID, MODEL_REVISION, sha256
from weather_repeatability import MeasuredGuidance, frozen_video, measure
from weather_state import (
    BASE_LR,
    UPDATES,
    diffusion_upper_step,
    read_checkpoint,
    restore_rng,
    rng_state,
    save_checkpoint,
)


NEGATIVE_PROMPT = "blurry, low quality, distorted, artifacts"


def render_clip(effect, model, view, matrices, background, start, frames):
    state = None
    for tick in range(start, start + frames):
        state, rgb, t, penalties = effect.render(view, matrices, tick, model, state)
        state = state.detached()
        yield linear_to_srgb(rgb + t * background), penalties


@torch.no_grad()
def render_video(effect, model, view, matrices, background, start, frames):
    return torch.stack(
        [
            rgb
            for rgb, _ in render_clip(
                effect, model, view, matrices, background, start, frames
            )
        ]
    )[None]


def backward_clip(
    effect, model, view, matrices, background, start, frames, grad, loss, scaler
):
    weights = background.new_tensor([0.1, 0.1, 0.1, 1.0, 1.0, 35.0])
    regularizer = 0.0
    for i, (rgb, penalties) in enumerate(
        render_clip(effect, model, view, matrices, background, start, frames)
    ):
        reg = penalties @ weights / frames
        regularizer += reg.detach().item()
        if rgb.requires_grad:
            torch.autograd.backward((rgb, scaler.scale(loss * reg)), (grad[0, i], None))
    return regularizer


def match_cfg(guidance, video, loss, grad, scaler, step, before):
    after = rng_state()
    reference = guidance.cfg_execution
    other = "sequential" if reference == "batch" else "batch"
    guidance.cfg_execution = other
    try:
        restore_rng(before)
        other_loss, other_grad = guidance.pixel_gradient(video, scaler, step)
    finally:
        guidance.cfg_execution = reference
        restore_rng(after)
    comparison = {
        "event": "cfg_comparison",
        "executions": [reference, other],
        "losses": [loss.item(), other_loss.item()],
        "relative_rgb_gradient_l2": ((grad - other_grad).norm() / grad.norm()).item(),
    }
    print(json.dumps(comparison, allow_nan=False), flush=True)
    if comparison["relative_rgb_gradient_l2"] > 0.05:
        raise ValueError(
            "Sequential and batch CFG input gradients differ by more than 5% relative L2"
        )


def compare_vae_memory(guidance, video, scaler, step, strategy, effect):
    # Lock the sampled latent, diffusion timestep and noise across the pair.
    rng = rng_state()
    samples = []
    try:
        for enabled in (False, True):
            started = monotonic()
            guidance.set_encoder_memory_optimization(enabled)
            restore_rng(rng)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                latent = guidance.encode_sds_latents(video).float().cpu()
            restore_rng(rng)
            loss, grad = guidance.pixel_gradient(video, scaler, step)
            samples.append((latent, loss.item(), grad.float().cpu().flatten()))
            print(
                json.dumps(
                    {
                        "event": "vae_memory_trial",
                        "effect": effect,
                        "strategy": strategy,
                        "enabled": enabled,
                        "seconds": monotonic() - started,
                        "torch_allocated_bytes": torch.cuda.max_memory_allocated(),
                        "torch_reserved_bytes": torch.cuda.max_memory_reserved(),
                    }
                ),
                flush=True,
            )
            del grad
    finally:
        guidance.set_encoder_memory_optimization(True)
        restore_rng(rng)
    (base_latent, base_loss, base_grad), (latent, loss, grad) = samples
    relative_latent = ((base_latent - latent).norm() / base_latent.norm()).item()
    relative_grad = ((base_grad - grad).norm() / base_grad.norm()).item()
    cosine = torch.nn.functional.cosine_similarity(base_grad, grad, dim=0).item()
    print(
        json.dumps(
            {
                "event": "vae_memory_comparison",
                "effect": effect,
                "strategy": strategy,
                "latent_relative_l2": relative_latent,
                "rgb_gradient_relative_l2": relative_grad,
                "rgb_gradient_cosine": cosine,
                "losses": [base_loss, loss],
            },
            allow_nan=False,
        ),
        flush=True,
    )
    if relative_latent > 0.005 or relative_grad > 0.05 or cosine < 0.999:
        raise ValueError(
            "VAE memory strategy did not meet the latent and RGB-gradient parity limits"
        )


def train(args):
    effect_config, _ = fixed_config(args.config)
    effect = fixed_effect(
        effect_config["effect"], args.tracks, args.config, bg_path=args.bg_path
    )
    _manifest, views = read_views(args.views)
    width, height, frames = (352, 240, 5) if args.small_fixture else (720, 480, 9)
    if any((v.width, v.height) != (width, height) for v in views):
        raise ValueError(
            f"SDS camera manifest must contain calibrated {width}x{height} inputs"
        )
    if not 1 <= args.stop_after <= UPDATES or args.checkpoint_interval < 1:
        raise ValueError("Invalid update boundary")
    last_start = effect.tracks.count - frames
    if last_start < 0 or (
        args.clip_start is not None and not 0 <= args.clip_start <= last_start
    ):
        raise ValueError("Track inventory does not support the requested clip")
    prompt = effect_config["optimization"]["prompt_template"].format(
        scene_description="outdoor tennis court"
    )
    if effect.name == "rain" and any(
        term in prompt.lower() for term in ("wet", "puddle")
    ):
        raise ValueError("Do not condition fixed-background rain on wet surfaces")
    plan = {
        "config_sha256": sha256(args.config),
        "tracks_sha256": effect.tracks.sha,
        "views_sha256": sha256(args.views),
        "effect": effect.name,
        "seed": args.seed,
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "prompt": prompt,
        "negative_prompt": args.negative_prompt,
        "frames": frames,
        "width": width,
        "height": height,
        "updates": UPDATES,
        "clip_start": args.clip_start,
        "offload": args.offload,
        "cfg_execution": args.cfg_execution,
        "vae_checkpoint": args.vae_checkpoint,
        "vae_slicing": args.vae_slicing,
        "vae_tiling": args.vae_tiling,
        "attention_slicing": args.attention_slicing,
        "host_activations": args.host_activations,
    }
    if args.vae_stripe_rows:
        plan["vae_stripe_rows"] = args.vae_stripe_rows
    if args.vae_cudnn_layout:
        plan["vae_cudnn_layout"] = "first_down_block"
    if args.checkpoint.exists() != args.resume:
        raise ValueError("An existing SDS checkpoint requires --resume")
    if args.repeatability_sample and args.repeatability_sample.exists():
        raise ValueError("An SDS repeatability sample must have a fresh output path")

    if args.validate_only:
        for view in views:
            view.tensors("cpu")
            view.background("cpu")
        start = args.clip_start if args.clip_start is not None else 0
        for tick in range(start, start + frames):
            effect.tracks.get_moving_data(tick)
        embeddings = torch.load(
            args.embedding_cache, map_location="cpu", weights_only=True
        )
        if embeddings["key"] != {
            "model": MODEL_ID,
            "revision": MODEL_REVISION,
            "dtype": "bfloat16",
            "prompt": prompt,
            "negative_prompt": args.negative_prompt,
        }:
            raise ValueError("T5 input does not match the fixed prompt and model")
        print(
            json.dumps(
                {
                    "event": "sds_input_preflight",
                    "plan": plan,
                    "checkpoint": str(args.checkpoint),
                    "parity": args.compare_vae_memory,
                    "repeatability_sample": str(args.repeatability_sample)
                    if args.repeatability_sample
                    else None,
                    "repeatability_deterministic": args.repeatability_deterministic,
                    "view_count": len(views),
                }
            ),
            flush=True,
        )
        return

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = effect.model("cuda")
    optimizer = torch.optim.Adam(model.parameters(), lr=BASE_LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=UPDATES, eta_min=BASE_LR * 0.05
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=128.0)
    started = monotonic()
    torch.cuda.reset_peak_memory_stats()
    guidance_class = (
        MeasuredGuidance if args.repeatability_sample else FixedWeatherGuidance
    )
    guidance = guidance_class(args, prompt, height, width)
    print(
        json.dumps(
            {
                "event": "sds_load",
                "seconds": monotonic() - started,
                "torch_allocated_bytes": torch.cuda.max_memory_allocated(),
                "torch_reserved_bytes": torch.cuda.max_memory_reserved(),
                "rss_peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            }
        ),
        flush=True,
    )
    step_start = (
        read_checkpoint(args.checkpoint, plan, model, optimizer, scheduler, scaler)
        if args.resume
        else 1
    )
    if step_start > args.stop_after:
        raise ValueError("SDS checkpoint has already reached the requested stop")
    for step in range(step_start, args.stop_after + 1):
        update_start = monotonic()
        torch.cuda.reset_peak_memory_stats()
        lr = scheduler.get_last_lr()[0]
        guidance.max_step = diffusion_upper_step(step)
        view = random.choice(views)
        start = (
            args.clip_start
            if args.clip_start is not None
            else random.randrange(last_start + 1)
        )
        matrices, background = view.tensors("cuda"), view.background("cuda")
        optimizer.zero_grad(set_to_none=True)
        if args.repeatability_sample:
            inputs = {
                key: value
                for key, value in plan.items()
                if key not in {"vae_stripe_rows", "vae_cudnn_layout"}
            }
            inputs.update(
                view=view.id,
                tick=start,
                step=step,
                t5_sha256=sha256(args.embedding_cache),
            )
            video = frozen_video(
                args.repeatability_sample.with_name("frozen-clip.pth"),
                inputs,
                lambda: render_video(
                    effect, model, view, matrices, background, start, frames
                ),
            )
            strategy = "baseline"
            if args.vae_stripe_rows:
                strategy = f"stripes_{args.vae_stripe_rows}"
            elif args.vae_cudnn_layout:
                strategy = "cudnn_layout_first_down_block"
            measure(
                guidance,
                video,
                scaler,
                step,
                args.repeatability_sample,
                inputs,
                strategy,
                args.repeatability_deterministic,
            )
            return
        video = render_video(effect, model, view, matrices, background, start, frames)
        trace = (
            SDSTensorTrace(step, view.id, start, scaler.get_scale())
            if step == args.trace_sds_step
            else None
        )
        guidance.sds_tensor_trace = trace
        if args.compare_vae_memory:
            strategy = (
                "cudnn_layout_first_down_block"
                if args.vae_cudnn_layout
                else f"stripes_{args.vae_stripe_rows}"
            )
            compare_vae_memory(guidance, video, scaler, step, strategy, effect.name)
            return
        before_cfg = rng_state() if args.compare_cfg and step == step_start else None
        try:
            loss, grad = guidance.pixel_gradient(video, scaler, step)
        except FloatingPointError:
            if trace:
                for name, parameter in model.named_parameters():
                    trace.observe(f"moving.{name}", parameter.grad, phase="backward")
            raise
        if before_cfg is not None:
            match_cfg(guidance, video, loss, grad, scaler, step, before_cfg)
        reg = backward_clip(
            effect, model, view, matrices, background, start, frames, grad, loss, scaler
        )
        scaler.unscale_(optimizer)
        if trace:
            for name, parameter in model.named_parameters():
                trace.observe(f"moving.{name}", parameter.grad, phase="backward")
        app = model.app_head.weight
        phys = model.phys_head.weight
        if app.grad is None or phys.grad is None:
            raise RuntimeError("Video-SDS produced no moving Gaussian gradient")
        app_norm, phys_norm = app.grad.norm().item(), phys.grad.norm().item()
        if not np.isfinite([app_norm, phys_norm]).all() or app_norm + phys_norm == 0:
            raise FloatingPointError(
                "Video-SDS particle gradients are nonfinite or all zero"
            )
        weight_before = app.detach().clone()
        opt_step = optimizer.state[app].get("step", torch.zeros(())).item()
        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        completed = (
            optimizer.state[app].get("step", torch.zeros(())).item() == opt_step + 1
        )
        updated = not torch.equal(app.detach(), weight_before)
        torch.cuda.synchronize()
        evidence = {
            "event": "sds_update",
            "step": step,
            "clip_start": start,
            "view": view.id,
            "effect": effect.name,
            "loss_sds": loss.item(),
            "weighted_physics_and_appearance": reg,
            "timestep_max": guidance.max_step,
            "lr": lr,
            "app_grad_norm": app_norm,
            "motion_grad_norm": phys_norm,
            "rgb_grad_norm": grad.norm().item() / previous_scale,
            "scaler_before": previous_scale,
            "scaler_after": scaler.get_scale(),
            "optimizer_step": completed,
            "appearance_weights_changed": updated,
            "torch_allocated_bytes": torch.cuda.max_memory_allocated(),
            "torch_reserved_bytes": torch.cuda.max_memory_reserved(),
            "rss_peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "seconds": monotonic() - update_start,
        }
        print(json.dumps(evidence, allow_nan=False), flush=True)
        if not completed or not updated:
            raise FloatingPointError(
                "GradScaler skipped the update or appearance weights did not change"
            )
        scheduler.step()
        if step % args.checkpoint_interval == 0 or step == args.stop_after:
            save_checkpoint(
                args.checkpoint, model, optimizer, scheduler, scaler, plan, step
            )


def main(argv):
    p = ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--tracks", type=Path, required=True)
    p.add_argument("--views", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--embedding-cache", type=Path, required=True)
    p.add_argument("--bg_path", default="")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--stop-after", type=int, default=UPDATES)
    p.add_argument("--checkpoint-interval", type=int, default=25)
    p.add_argument("--trace-sds-step", type=int)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--negative-prompt", default=NEGATIVE_PROMPT)
    p.add_argument(
        "--offload", choices=("model", "sequential", "none"), default="model"
    )
    p.add_argument("--cfg-execution", choices=("batch", "sequential"), default="batch")
    p.add_argument("--vae-checkpoint", action="store_true")
    p.add_argument("--vae-tiling", action="store_true")
    p.add_argument("--vae-slicing", action="store_true")
    p.add_argument("--attention-slicing", action="store_true")
    p.add_argument("--host-activations", action="store_true")
    p.add_argument("--small-fixture", action="store_true")
    p.add_argument(
        "--clip-start", type=int, help="Fixed representative tick for a bounded smoke"
    )
    p.add_argument("--compare-cfg", action="store_true")
    p.add_argument("--vae-stripe-rows", type=int, default=0)
    p.add_argument("--vae-cudnn-layout", action="store_true")
    p.add_argument("--compare-vae-memory", "--compare-vae-stripes", action="store_true")
    p.add_argument("--repeatability-sample", type=Path)
    p.add_argument("--repeatability-deterministic", action="store_true")
    p.add_argument("--validate-only", action="store_true")
    args = p.parse_args(argv)
    if args.trace_sds_step is not None and not 1 <= args.trace_sds_step <= args.stop_after:
        p.error("The traced SDS step must be within the requested interval")
    strategies = (args.vae_stripe_rows, args.vae_tiling, args.vae_cudnn_layout)
    if args.vae_stripe_rows < 0 or sum(map(bool, strategies)) > 1:
        p.error("Choose one VAE memory strategy with a nonnegative stripe size")
    if args.compare_vae_memory and not (
        args.small_fixture
        and (args.vae_stripe_rows or args.vae_cudnn_layout)
        and not args.compare_cfg
        and args.cfg_execution == "batch"
    ):
        p.error("VAE parity requires a small fixture, a memory strategy and batch CFG")
    if args.repeatability_sample and not (
        args.small_fixture
        and args.cfg_execution == "batch"
        and args.stop_after == 1
        and not any(
            (args.resume, args.compare_cfg, args.compare_vae_memory, args.vae_tiling)
        )
    ):
        p.error(
            "Repeatability sampling requires one small batch-CFG step without resume"
        )
    if args.repeatability_deterministic and not (
        args.repeatability_sample and not any(strategies)
    ):
        p.error(
            "Determinism testing requires the unchanged encoder and a repeatability sample"
        )
    train(args)
