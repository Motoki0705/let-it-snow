"""Shared moving-only neural dynamics for derived rain and fog."""

from dataclasses import dataclass

import numpy as np
import torch

from diff_gaussian_rasterization import (
    GaussianRasterizationSettings,
    GaussianRasterizer,
)
from models.gaussian_matrices import GaussianMatrices
from weather_camera import srgb_to_linear
from weather_io import Tracks, fixed_config, sha256


@dataclass(frozen=True)
class MovingState:
    tick: int
    appearance: dict
    xyz: torch.Tensor
    velocity: torch.Tensor

    def detached(self):
        return MovingState(
            self.tick,
            {key: value.detach() for key, value in self.appearance.items()},
            self.xyz.detach(),
            self.velocity.detach(),
        )


class MovingWeather:
    def __init__(self, simulation_dir, config_path, bg_path=""):
        if bg_path != "":
            raise ValueError(
                "Derived rain/fog requires bg_path='' and a fixed dry background"
            )
        cfg, self.appearance = fixed_config(config_path)
        self.name = cfg["effect"]
        if self.name != self.effect:
            raise ValueError(f"Expected {self.effect} configuration")
        self.tracks = Tracks(simulation_dir)
        if self.tracks.manifest["effect"] != self.name or self.tracks.manifest[
            "config_sha256"
        ] != sha256(config_path):
            raise ValueError(
                "MPM trajectory belongs to a different effect configuration"
            )
        if self.tracks.max_active < 1:
            raise ValueError("No moving particles in trajectory")

    def get_moving_gaussians(self):
        n = self.tracks.max_active
        a = self.appearance
        scale = np.broadcast_to(np.asarray(a.scale, np.float32), (n, 3)).copy()
        opacity = np.full((n, 1), a.opacity, dtype=np.float32)
        color = np.broadcast_to(np.asarray(a.colors, np.float32), (n, 3)).copy()
        rotation = np.broadcast_to(np.asarray([1, 0, 0, 0], np.float32), (n, 4)).copy()
        return scale, opacity, color, rotation

    def get_fallen_gaussians(self):
        # Retired particles live in the MPM ledger at the retirement tick.
        # This path assigns them zero visible opacity and never runs gm_fallen.
        return tuple(np.empty((0, n), np.float32) for n in (3, 1, 3, 4))

    def get_moving_data(self, tick):
        return self.tracks.get_moving_data(tick)

    def model(self, device):
        scale, alpha, color, quat = self.get_moving_gaussians()
        return GaussianMatrices(
            alpha, scale, color, quat, hidden_dim=128, device=device, mode="full"
        )

    def advance(self, tick, model, state):
        device = model.device
        data = self.get_moving_data(tick)
        n = len(data["ids"])
        xyz = torch.from_numpy(data["pos_t"]).to(device)
        xyz_previous = torch.from_numpy(data["pos_t_minus_1"]).to(device)
        velocity = torch.from_numpy(data["velocity"]).to(device)
        appearance = model.get_initial_state(count=n)
        if state is not None:
            if state.tick != tick - 1:
                raise ValueError("Recurrent state must advance by one tick")
            rows = data["previous_row"]
            target = torch.from_numpy(np.flatnonzero(rows >= 0)).to(device)
            source = torch.from_numpy(rows[rows >= 0]).to(device)
            xyz_previous[target] = state.xyz[source]
            velocity_input = velocity.clone()
            velocity_input[target] = state.velocity[source]
            for key, value in appearance.items():
                value[target] = state.appearance[key][source]
        else:
            velocity_input = velocity
        if n == 0:
            scale, alpha, color, rotation = (
                appearance[key] for key in ("scale", "opacity", "color", "rotation")
            )
            losses = torch.zeros(6, device=device)
            return (
                MovingState(tick, appearance, xyz, velocity),
                (xyz, scale, alpha, color, rotation),
                losses,
            )
        (new_appearance, new_xyz, new_velocity), rendered = model.step(
            slice(n),
            tick,
            appearance,
            xyz_previous,
            velocity_input,
            xyz,
            velocity,
        )
        (
            scale,
            alpha,
            color,
            xyz,
            rotation,
            pos_loss,
            rot_loss,
            vel_loss,
            op_loss,
            sc_loss,
            col_loss,
        ) = rendered[:11]
        return (
            MovingState(tick, new_appearance, new_xyz, new_velocity),
            (xyz, scale, alpha, color, rotation),
            torch.stack([pos_loss, vel_loss, rot_loss, op_loss, sc_loss, col_loss]),
        )

    def render(
        self, view, matrices, tick, model, state=None, *, refine=True, strength=1.0
    ):
        if refine:
            state, particles, losses = self.advance(tick, model, state)
        else:
            xyz = torch.from_numpy(self.get_moving_data(tick)["pos_t"]).to(model.device)
            prior = model.get_initial_state(count=len(xyz))
            particles = (
                xyz,
                prior["scale"].exp(),
                prior["opacity"].sigmoid(),
                prior["color"],
                prior["rotation"],
            )
            state, losses = None, torch.zeros(6, device=model.device)
        rgb, transmittance = render_layer(view, matrices, particles, strength=strength)
        return state, rgb, transmittance, losses


def render_layer(view, matrices, particles, *, strength=1.0):
    world_view, full_proj, center, proxy = matrices
    xyz, scale, alpha, color, rotation = particles
    if len(xyz) == 0:
        return (
            xyz.new_zeros((3, view.height, view.width)),
            xyz.new_ones((view.height, view.width)),
        )
    alpha = (
        -torch.expm1(strength * torch.log1p(-alpha.clamp_max(1 - 1e-7)))
        if strength != 1
        else alpha
    )
    settings = GaussianRasterizationSettings(
        image_height=view.height,
        image_width=view.width,
        tanfovx=view.width / (2 * view.K[0, 0]),
        tanfovy=view.height / (2 * view.K[1, 1]),
        bg=xyz.new_zeros(3),
        scale_modifier=1.0,
        viewmatrix=world_view,
        projmatrix=full_proj,
        sh_degree=0,
        campos=center,
        prefiltered=False,
        debug=False,
        proxy_z=proxy,
        return_transmittance=True,
        z_near=view.near,
        z_far=view.far,
    )
    rgb, _, _, _, _, transmittance = GaussianRasterizer(settings)(
        means3D=xyz.contiguous(),
        means2D=torch.zeros_like(xyz),
        opacities=alpha.contiguous(),
        colors_precomp=srgb_to_linear(color).contiguous(),
        scales=scale.contiguous(),
        rotations=rotation.contiguous(),
        distill_feats=xyz.new_empty(0),
    )
    return rgb, transmittance
