"""Resumable fixed-ground entry point backed by the public MPM solver."""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import monotonic

import numpy as np
import taichi as ti
from plyfile import PlyData
from tqdm import trange

from taichi_elements.engine.mpm_solver import MPMSolver
from weather_io import TRACK_DTYPE, atomic_write, fixed_config, sha256, write_json

GROUND_Y = 0.05


@ti.data_oriented
class ResumableMPM(MPMSolver):
    @ti.kernel
    def retain_fog_inside_domain(self):
        # Fog drifts horizontally. The public snow Y-displacement rule would
        # retire stationary-height fog at its birth tick.
        for i in self.x:
            if self.material[i] != self.material_stationary:
                point = self.x[i]
                if (
                    point[1] < GROUND_Y
                    or min(point[0], point[2]) < 0
                    or max(point[0], point[2]) > 1
                    or point[1] > 1
                ):
                    self.active[i] = 0

    @ti.kernel
    def load_particle_fields(
        self,
        position: ti.types.ndarray(),
        velocity: ti.types.ndarray(),
        material: ti.types.ndarray(),
        color: ti.types.ndarray(),
        active: ti.types.ndarray(),
        rotation: ti.types.ndarray(),
        deformation: ti.types.ndarray(),
        affine: ti.types.ndarray(),
        plasticity: ti.types.ndarray(),
        motion_override: ti.types.ndarray(),
    ):
        for i in range(position.shape[0]):
            self.material[i] = material[i]
            self.color[i] = color[i]
            self.active[i] = active[i]
            self.Jp[i] = plasticity[i]
            self.particle_motion_override_flag[i] = motion_override[i]
            for a in ti.static(range(3)):
                self.x[i][a] = position[i, a]
                self.v[i][a] = velocity[i, a]
                for b in ti.static(range(3)):
                    self.particle_R[i][a, b] = rotation[i, a, b]
                    self.F[i][a, b] = deformation[i, a, b]
                    self.C[i][a, b] = affine[i, a, b]
        self.n_particles[None] = position.shape[0]

    def save_state(self, path, next_tick, rng):
        fields = self.particle_info()
        n = len(fields["active"])
        affine = np.empty((n, 3, 3), dtype=np.float32)
        plasticity = np.empty(n, dtype=np.float32)
        motion_override = np.empty(n, dtype=np.int32)
        self.copy_dynamic_nnd(affine, self.C)
        self.copy_dynamic(plasticity, self.Jp)
        self.copy_dynamic(motion_override, self.particle_motion_override_flag)
        atomic_write(
            path,
            lambda handle: np.savez(
                handle,
                **fields,
                affine=affine,
                plasticity=plasticity,
                motion_override=motion_override,
                next_tick=next_tick,
                rng=json.dumps(rng.bit_generator.state),
                time=self.t,
                substeps=self.total_substeps,
                max_velocity=self.all_time_max_velocity,
            ),
        )

    def load_state(self, path, rng):
        with np.load(path, allow_pickle=False) as state:
            self.load_particle_fields(
                *(
                    state[key]
                    for key in (
                        "position",
                        "velocity",
                        "material",
                        "color",
                        "active",
                        "rotation",
                        "F",
                        "affine",
                        "plasticity",
                        "motion_override",
                    )
                )
            )
            self.t = float(state["time"])
            self.total_substeps = int(state["substeps"])
            self.all_time_max_velocity = float(state["max_velocity"])
            rng.bit_generator.state = json.loads(state["rng"].item())
            return int(state["next_tick"])


def read_xyz(path):
    vertex = PlyData.read(path)["vertex"]
    xyz = np.stack([vertex[key] for key in "xyz"], axis=1).astype(np.float64)
    if len(xyz) == 0 or not np.isfinite(xyz).all():
        raise ValueError(f"Invalid vertices in {path}")
    return xyz


def domain_transform(spec):
    rotation = np.asarray(spec["ground_R"], dtype=np.float64)
    translation = np.asarray(spec["ground_T"], dtype=np.float64)
    low, high = np.asarray(spec["bounds_in_ground"], dtype=np.float64)
    if (
        spec["schema"] != "fixed_weather_domain_v1"
        or rotation.shape != (3, 3)
        or translation.shape != (3,)
        or not np.isfinite(translation).all()
        or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-7)
        or not np.isclose(np.linalg.det(rotation), 1.0)
        or low[1] != 0
        or not np.isfinite([low, high]).all()
        or np.any(high <= low)
    ):
        raise ValueError("Invalid fixed y-up ground transform/domain")
    # Equal horizontal scale preserves x:z aspect. Set y=0 to the grid floor.
    horizontal_span = float(max(high[0] - low[0], high[2] - low[2]))
    longest_side = horizontal_span / 0.9
    y_len = high[1] / ((0.95 - GROUND_Y) * longest_side)
    divisor = longest_side * np.array([1.0, y_len, 1.0])
    shift = np.array([0.5, GROUND_Y, 0.5]) - ((low + high) * [0.5, 0, 0.5]) / divisor
    horizontal_min = low / divisor + shift
    horizontal_max = high / divisor + shift
    record = {
        "ground_R": rotation.tolist(),
        "ground_T": translation.tolist(),
        "longest_side": longest_side,
        "y_len": y_len,
        "shift_constant": shift.tolist(),
        "floor_sim_y": GROUND_Y,
        "scene_units_per_sim_axis": divisor.tolist(),
    }
    return rotation, translation, divisor, shift, horizontal_min, horizontal_max, record


def run(args):
    # Import the unchanged material selection and seeded emission rules lazily.
    from simulate import emit_particles, resolve_material

    config, _ = fixed_config(args.config)
    sc = config["simulation"]
    total_ticks = sc["num_simulation_steps"]
    stop = args.stop_after if args.stop_after is not None else total_ticks
    if (
        not 0 < stop <= total_ticks
        or args.seed < 0
        or args.seed >= 2**32
        or not 0 < args.device_memory_GB <= 11
        or not 0 < args.dt <= 0.1
        or args.checkpoint_interval < 1
    ):
        raise ValueError(
            "Invalid ticks, seed, CUDA pool, checkpoint interval or integration step"
        )
    domain = json.loads(args.domain.read_text())
    rotation, translation, divisor, shift, low, high, transform = domain_transform(
        domain
    )
    scene, mesh = read_xyz(args.points), read_xyz(args.mesh_path)
    mesh_lo, mesh_hi = mesh.min(axis=0), mesh.max(axis=0)
    scene = scene[np.all((scene >= mesh_lo) & (scene <= mesh_hi), axis=1)]
    scene = (scene @ rotation.T + translation) / divisor + shift
    inside = np.all((scene >= low - 1e-6) & (scene <= high + 1e-6), axis=1)
    stationary = np.ascontiguousarray(scene[inside], dtype=np.float32)
    if len(stationary) < 1:
        raise ValueError("The proxy mesh/domain keeps no stationary 3DGS points")
    maximum = (
        len(stationary)
        + ((total_ticks - 1) // sc["emission_interval"] + 1)
        * sc["num_particles_per_emission"]
    )
    if maximum > 2**21:
        raise ValueError(
            f"Public maximum of 2**21 MPM slots would be exceeded ({maximum})"
        )
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=True)
    metadata_path, checkpoint = root / "simulation.json", root / "resume.npz"
    plan = {
        "effect": config["effect"],
        "config_sha256": sha256(args.config),
        "ground_sha256": sha256(args.domain),
        "points_sha256": sha256(args.points),
        "mesh_sha256": sha256(args.mesh_path),
        "seed": args.seed,
        "solver_dt": args.dt,
        "scheduled_ticks": total_ticks,
        "stationary": len(stationary),
        "transform": transform,
    }
    if (root / "manifest.json").exists():
        raise ValueError("The trajectory is already complete")
    if metadata_path.exists():
        if not args.resume or json.loads(metadata_path.read_text()) != plan:
            raise ValueError(
                "Existing simulation requires --resume with identical fixed inputs"
            )
    else:
        if args.resume:
            raise ValueError("No prior simulation to resume")
        write_json(metadata_path, plan)

    start = monotonic()
    ti.init(
        arch=ti.cuda,
        enable_fallback=False,
        device_memory_GB=args.device_memory_GB,
        random_seed=args.seed % (2**31),
    )
    rng = np.random.default_rng(args.seed)
    solver = ResumableMPM(
        res=(sc["grid_resolution"],) * 3,
        size=1,
        max_num_particles=2**21,
        E_scale=sc["youngs_modulus"],
        poisson_ratio=sc["poisson_ratio"],
        unbounded=True,
        g2p2g_allowed_cfl=0.1,
        use_voxelizer=False,
    )
    solver.add_surface_collider(
        (0.0, GROUND_Y, 0.0), normal=(0, 1, 0), surface=solver.surface_sticky
    )
    solver.set_gravity(tuple(sc["gravity"]))
    begin = 0
    if args.resume and checkpoint.exists():
        begin = solver.load_state(checkpoint, rng)
    else:
        solver.add_particles(
            stationary, material=solver.material_stationary, color=0xFFFF00
        )
    if begin >= stop:
        raise ValueError("The requested stopping tick has already been reached")
    n_static = len(stationary)
    material = resolve_material(sc["material_type"])
    print(
        json.dumps(
            {
                "event": "mpm_start",
                "init_seconds": monotonic() - start,
                "start_tick": begin,
                "stationary": n_static,
            }
        ),
        flush=True,
    )
    for tick in trange(begin, stop, desc=config["effect"]):
        tick_start = monotonic()
        if tick % sc["emission_interval"] == 0:
            emit_particles(solver, material, sc, rng=rng, horizontal_bounds=(low, high))
        n = solver.n_particles[None]
        pos = np.empty((n, 3), dtype=np.float32)
        active = np.empty(n - n_static, dtype=np.int32)
        solver.copy_ranged(active, solver.active, n_static, n)
        prev_active = active == 1
        if config["effect"] == "rain":
            solver.copy_dynamic_nd(pos, solver.x)
        solver.step(args.dt, override_velocity=[0, 0, 0])
        if config["effect"] == "fog":
            solver.retain_fog_inside_domain()
        else:
            solver.update_active_snow_particles(pos, sc["active_threshold"])
        solver.copy_ranged(active, solver.active, n_static, n)
        current_active = active == 1
        newly_retired = prev_active & ~current_active
        selected = np.flatnonzero(current_active | newly_retired)
        solver.copy_dynamic_nd(pos, solver.x)
        world_pos = (
            (pos[n_static + selected] - shift) * divisor - translation
        ) @ rotation
        if not np.isfinite(world_pos).all():
            raise ValueError(f"Non-finite MPM coordinates at tick {tick}")
        records = np.empty(len(selected), dtype=TRACK_DTYPE)
        records["id"], records["pos"], records["retired"] = (
            selected,
            world_pos,
            newly_retired[selected],
        )
        atomic_write(
            root / f"{tick:06d}.npy",
            lambda handle: np.save(handle, records, allow_pickle=False),
        )
        print(
            json.dumps(
                {
                    "event": "mpm_tick",
                    "tick": tick,
                    "active": int(current_active.sum()),
                    "retired": int(newly_retired.sum()),
                    "seconds": monotonic() - tick_start,
                    "bytes": records.nbytes,
                }
            ),
            flush=True,
        )
        if (tick + 1) % args.checkpoint_interval == 0 or tick + 1 == stop:
            solver.save_state(checkpoint, tick + 1, rng)

    # Each successful segment is usable for diagnostics and later segments can resume.
    ticks = []
    for tick in range(stop):
        path = root / f"{tick:06d}.npy"
        records = np.load(path, mmap_mode="r", allow_pickle=False)
        retired = int(records["retired"].sum())
        ticks.append(
            {
                "active": len(records) - retired,
                "retired": retired,
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
            }
        )
    manifest = {
        **plan,
        "schema": "fixed_weather_tracks_v1",
        "ticks": ticks,
        "complete": stop == total_ticks,
    }
    write_json(
        root / ("manifest.json" if stop == total_ticks else "partial-manifest.json"),
        manifest,
    )


def main(argv):
    p = ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--domain", type=Path, required=True)
    p.add_argument(
        "--points",
        type=Path,
        required=True,
        help="Static 3DGS PLY in NHT scene coordinates",
    )
    p.add_argument("--mesh-path", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--device-memory-GB", type=float, default=2.0)
    p.add_argument("--dt", type=float, default=0.004)
    p.add_argument("--stop-after", type=int)
    p.add_argument("--checkpoint-interval", type=int, default=50)
    p.add_argument("--resume", action="store_true")
    run(p.parse_args(argv))
