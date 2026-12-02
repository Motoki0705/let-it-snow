"""File contracts for the fixed-background rain/fog experiment."""

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


TRACK_DTYPE = np.dtype(
    [
        ("id", "<i8"),
        ("pos", "<f4", (3,)),
        ("retired", "?"),
    ]
)
MODEL_ID = "zai-org/CogVideoX-2b"
MODEL_REVISION = "1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01"


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def atomic_write(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path, data):
    atomic_write(
        path,
        lambda handle: handle.write(
            (
                json.dumps(data, sort_keys=True, allow_nan=False, indent=2) + "\n"
            ).encode()
        ),
    )


def number(value, name, minimum, maximum=math.inf, *, strict_minimum=False):
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or not minimum <= value <= maximum
        or (strict_minimum and value == minimum)
    ):
        raise ValueError(f"Invalid numeric value for {name}: {value!r}")
    return float(value)


def scale_vector(value, name):
    values = value if isinstance(value, list) else [value] * 3
    if len(values) != 3:
        raise ValueError(f"{name} needs a positive scalar or three positive components")
    return tuple(number(v, name, 0.0, strict_minimum=True) for v in values)


@dataclass(frozen=True)
class Appearance:
    scale: tuple
    opacity: float
    colors: tuple


def unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate configuration field {key!r}")
        result[key] = value
    return result


def fixed_config(path):
    config = json.loads(Path(path).read_text(), object_pairs_hook=unique_json_object)
    if not isinstance(config, dict) or config.keys() != {
        "effect",
        "appearance",
        "simulation",
        "optimization",
    }:
        raise ValueError(
            "Expected the public effect/appearance/simulation/optimization configuration"
        )
    if config["effect"] not in ("rain", "fog"):
        raise ValueError("Fixed-background dynamics supports rain and fog")
    appearance = config["appearance"]
    if not isinstance(appearance, dict) or appearance.keys() != {
        "scale",
        "surface_scale",
        "opacity",
        "surface_offset",
        "colors",
    }:
        raise ValueError("Invalid appearance fields")
    colors = appearance["colors"]
    if not isinstance(colors, list) or len(colors) != 3:
        raise ValueError("appearance.colors needs three sRGB components")
    scale_vector(appearance["surface_scale"], "surface_scale")
    number(appearance["surface_offset"], "surface_offset", 0)
    normalized = Appearance(
        scale_vector(appearance["scale"], "scale"),
        number(appearance["opacity"], "opacity", 0, 1, strict_minimum=True),
        tuple(number(v, "color", 0, 1) for v in colors),
    )
    if not 0.01 <= normalized.opacity <= 0.99:
        raise ValueError(
            "Moving Gaussian opacity is constrained to [0.01, 0.99] by GaussianMatrices"
        )
    return config, normalized


def previous_positions(ids, xyz, previous_ids, previous_xyz):
    """Join sorted live IDs. Births begin at their first observed position."""
    if len(previous_ids) == 0:
        return xyz.copy(), np.full(len(ids), -1, dtype=np.int64)
    indices = np.searchsorted(previous_ids, ids).clip(max=len(previous_ids) - 1)
    matched = previous_ids[indices] == ids
    prior = xyz.copy()
    prior[matched] = previous_xyz[indices[matched]]
    return prior, np.where(matched, indices, -1)


class Tracks:
    def __init__(self, root):
        self.root = Path(root)
        manifest = self.root / "manifest.json"
        self.manifest = json.loads(manifest.read_text())
        self.sha = sha256(manifest)
        if (
            self.manifest.get("schema") != "fixed_weather_tracks_v1"
            or self.manifest.get("complete") is not True
            or not self.manifest["ticks"]
        ):
            raise ValueError("Expected a complete fixed-weather trajectory")
        self.count = len(self.manifest["ticks"])
        self.max_active = max(entry["active"] for entry in self.manifest["ticks"])
        self._verified = set()

    def _read(self, tick):
        if not 0 <= tick < self.count:
            raise ValueError(f"Missing MPM tick {tick}")
        entry = self.manifest["ticks"][tick]
        path = self.root / f"{tick:06d}.npy"
        if tick not in self._verified:
            if sha256(path) != entry["sha256"]:
                raise ValueError(f"MPM tick {tick} changed")
            self._verified.add(tick)
        records = np.load(path, mmap_mode="r", allow_pickle=False)
        if (
            records.ndim != 1
            or records.dtype != TRACK_DTYPE
            or len(records) != entry["active"] + entry["retired"]
        ):
            raise ValueError(f"Invalid MPM tick {tick}")
        return records

    def get_moving_data(self, tick):
        current = self._read(tick)
        current = current[~current["retired"]]
        ids = np.ascontiguousarray(current["id"])
        xyz = np.ascontiguousarray(current["pos"])
        if np.any(ids < 0) or np.any(np.diff(ids) <= 0) or not np.isfinite(xyz).all():
            raise ValueError(f"Invalid or unsorted particle data at {tick}")
        previous = self._read(tick - 1) if tick > 0 else current[:0]
        previous = previous[~previous["retired"]]
        prior, match = previous_positions(ids, xyz, previous["id"], previous["pos"])
        return {
            "ids": ids,
            "pos_t": xyz,
            "pos_t_minus_1": prior,
            "velocity": xyz - prior,
            "previous_row": match,
        }
