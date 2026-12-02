"""Roll out moving rain/fog and write dry-background-independent weather layers."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import json
from time import monotonic

import numpy as np
import torch

from effects import fixed_effect
from effects.moving_weather import render_layer
from weather_camera import read_views
from weather_io import atomic_write, fixed_config, number, sha256, write_json


def motion_weights(model, checkpoint, config_path, effect, diagnostic):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved.get("schema") != "fixed_weather_sds_v1":
        raise ValueError("Expected a derived rain/fog model")
    plan = saved["plan"]
    if plan["effect"] != effect or plan["config_sha256"] != sha256(config_path):
        raise ValueError("SDS checkpoint and requested effect/config do not match")
    if not diagnostic and (
        saved["step"],
        plan["frames"],
        plan["width"],
        plan["height"],
    ) != (1000, 9, 720, 480):
        raise ValueError(
            "Expected the completed 1,000-update 9-frame 720x480 SDS model"
        )
    state = saved["moving_state"]
    # Each episode can have a different number of active rows. Every row uses
    # the same immutable appearance prior; only the learned network is shared.
    initial = model.state_dict()
    for key in initial:
        if key.startswith("original_"):
            if not torch.equal(state[key][0], initial[key][0].cpu()):
                raise ValueError(f"Appearance prior differs for {key}")
            state[key] = initial[key]
    model.load_state_dict(state, strict=True)
    model.eval()


@torch.no_grad()
def render(args):
    scene, views = read_views(args.views)
    episodes = scene["episodes"]
    view_rows = {row["id"]: row for row in scene["views"]}
    work = defaultdict(lambda: defaultdict(list))
    for view in views:
        row = view_rows[view.id]
        episode_id, tick = row["episode"], row["tick"]
        if episode_id not in episodes or type(tick) is not int or tick < 0:
            raise ValueError(f"Unknown episode or invalid tick for {view.id}")
        work[episode_id][tick].append(view)

    args.output.mkdir(parents=True, exist_ok=False)
    torch.cuda.reset_peak_memory_stats()
    results = {}
    for episode_id, ticks in sorted(work.items()):
        episode = episodes[episode_id]
        config = args.views.parent / episode["config"]["path"]
        checkpoint = args.views.parent / episode["checkpoint"]["path"]
        tracks = args.views.parent / episode["tracks"]["path"]
        for path, pin in [
            (config, episode["config"]),
            (checkpoint, episode["checkpoint"]),
            (tracks / "manifest.json", episode["tracks"]),
        ]:
            if sha256(path) != pin["sha256"]:
                raise ValueError(f"Changed episode input {path}")
        cfg, _ = fixed_config(config)
        effect = fixed_effect(cfg["effect"], tracks, config, bg_path="")
        sim = effect.tracks.manifest
        if (
            sim["seed"] != episode["seed"]
            or sim["effect"] != episode["effect"]
            or max(ticks) >= effect.tracks.count
        ):
            raise ValueError(
                f"Episode {episode_id} does not match its fixed trajectory"
            )
        model = effect.model("cuda")
        motion_weights(
            model, checkpoint, config, cfg["effect"], args.diagnostic_incomplete
        )
        state = None
        rollout = monotonic()
        draw_seconds = 0.0
        for tick in range(max(ticks) + 1):
            state, particles, _ = effect.advance(tick, model, state)
            for view in ticks.get(tick, []):
                started = monotonic()
                strength = number(
                    view_rows[view.id]["opacity_strength"],
                    "opacity_strength",
                    0,
                    strict_minimum=True,
                )
                rgb, trans = render_layer(
                    view, view.tensors("cuda"), particles, strength=strength
                )
                path = args.output / f"{view.id}.npz"
                atomic_write(
                    path,
                    lambda h: np.savez(
                        h,
                        rgb=rgb.permute(1, 2, 0).cpu().numpy(),
                        transmittance=trans.cpu().numpy(),
                    ),
                )
                elapsed = monotonic() - started
                draw_seconds += elapsed
                results[view.id] = {
                    "sha256": sha256(path),
                    "episode": episode_id,
                    "tick": tick,
                    "seconds": elapsed,
                    "bytes": path.stat().st_size,
                    "gaussians": len(particles[0]),
                }
        torch.cuda.synchronize()
        print(
            json.dumps(
                {
                    "event": "rollout",
                    "episode": episode_id,
                    "ticks": max(ticks) + 1,
                    "seconds": monotonic() - rollout - draw_seconds,
                }
            ),
            flush=True,
        )
    write_json(
        args.output / "result.json",
        {
            "schema": "fixed_weather_layers_v1",
            "input_sha256": sha256(args.views),
            "images": results,
            "torch_allocated_bytes": torch.cuda.max_memory_allocated(),
            "torch_reserved_bytes": torch.cuda.max_memory_reserved(),
        },
    )


def main(argv):
    p = ArgumentParser(description=__doc__)
    p.add_argument("--views", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--diagnostic-incomplete", action="store_true")
    render(p.parse_args(argv))
