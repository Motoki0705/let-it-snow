"""Calibrated fixed input raster for the derived rain and fog path."""

from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np
import torch

from weather_io import sha256


def srgb_to_linear(rgb):
    return torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(rgb):
    return torch.where(
        rgb <= 0.0031308,
        12.92 * rgb,
        1.055 * rgb.clamp_min(0.0031308) ** (1 / 2.4) - 0.055,
    )


def projection_from_K(K, width, height, near, far):
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    return np.array(
        [
            [2 * fx / width, 0, 2 * (cx + 0.5) / width - 1, 0],
            [0, 2 * fy / height, 2 * (cy + 0.5) / height - 1, 0],
            [0, 0, far / (far - near), -far * near / (far - near)],
            [0, 0, 1, 0],
        ],
        dtype=np.float32,
    )


@dataclass(frozen=True)
class View:
    id: str
    width: int
    height: int
    near: float
    far: float
    K: np.ndarray
    pose: np.ndarray
    files: dict
    support: tuple

    @classmethod
    def from_row(cls, row, base):
        key = row["id"]
        w, h = row["width"], row["height"]
        near, far = float(row["near"]), float(row["far"])
        K, pose = (
            np.array(row["K"], np.float64).reshape(3, 3),
            np.array(row["camera_to_nht_scene"], np.float64).reshape(4, 4),
        )
        rotation = pose[:3, :3]
        if (
            not re.fullmatch(r"[a-zA-Z0-9_-]+", key)
            or type(w) is not int
            or type(h) is not int
            or min(w, h) < 1
            or not np.isfinite([near, far]).all()
            or not 0 < near < far
            or not np.isfinite(K).all()
            or not np.isfinite(pose).all()
            or min(K[0, 0], K[1, 1]) <= 0
            or K[0, 1] != 0
            or K[1, 0] != 0
            or not np.array_equal(K[2], [0, 0, 1])
            or not np.array_equal(pose[3], [0, 0, 0, 1])
            or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-6)
        ):
            raise ValueError(f"Invalid camera {key}")
        support = tuple(row.get("support", [0, 0, w, h]))
        x0, y0, x1, y1 = support
        if any(type(v) is not int for v in support) or not (
            0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h
        ):
            raise ValueError(f"Invalid sample support for {key}")
        files = {
            name: (base / entry["path"], entry["sha256"])
            for name, entry in row["files"].items()
        }
        return cls(key, w, h, near, far, K, pose, files, support)

    def array(self, name):
        path, digest = self.files[name]
        if sha256(path) != digest:
            raise ValueError(f"Changed {name} for {self.id}")
        return np.load(path, allow_pickle=False)

    def tensors(self, device):
        w2c = np.linalg.inv(self.pose).astype(np.float32)
        world_view = torch.as_tensor(w2c.T.copy(), device=device)
        projection = projection_from_K(
            self.K, self.width, self.height, self.near, self.far
        )
        full_proj = world_view @ torch.as_tensor(projection.T.copy(), device=device)
        center = torch.as_tensor(self.pose[:3, 3].astype(np.float32), device=device)
        proxy = self.array("proxy_z")
        if (
            proxy.shape != (self.height, self.width)
            or proxy.dtype != np.float32
            or not np.all(proxy > 0)
        ):
            raise ValueError(f"Expected positive camera-Z proxy or +inf for {self.id}")
        x0, y0, x1, y1 = self.support
        if self.support != (0, 0, self.width, self.height):
            support = np.zeros(proxy.shape, dtype=bool)
            support[y0:y1, x0:x1] = True
            # Zero cutoff makes the outside-letterbox weather layer transparent.
            proxy[~support] = 0
        return (
            world_view,
            full_proj.contiguous(),
            center,
            torch.as_tensor(proxy, device=device),
        )

    def background(self, device):
        rgb = self.array("rgb")
        if (
            rgb.shape != (self.height, self.width, 3)
            or rgb.dtype not in (np.float32, np.uint8)
            or not np.isfinite(rgb).all()
            or np.any(rgb < 0)
            or (rgb.dtype == np.float32 and np.any(rgb > 1))
        ):
            raise ValueError(f"Invalid sRGB background for {self.id}")
        image = torch.as_tensor(rgb, device=device).permute(2, 0, 1).float()
        if rgb.dtype == np.uint8:
            image = image / 255
        return srgb_to_linear(image)


def read_views(path):
    path = Path(path)
    payload = json.loads(path.read_text())
    if payload.get("schema") != "fixed_weather_views_v1" or not payload.get("views"):
        raise ValueError(
            "Expected a fixed_weather_views_v1 manifest with at least one view"
        )
    views = [View.from_row(row, path.parent) for row in payload["views"]]
    if len({view.id for view in views}) != len(views):
        raise ValueError("Duplicate fixed-weather view IDs")
    return payload, views
