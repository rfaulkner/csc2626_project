"""ManiSkill3 tabletop task families for CSC2626 interactive IL experiments.

Implements four Panda manipulation families across `semantic` (randomized
instructions + distractors / preconditions), `exec` (fixed order, smaller
cubes, wider poses, random pushes), and `mixed` (both semantic and execution
difficulty in the same variant):
  - OrderedStack-v0 (`stack`):       stack 3 cubes in instructed order (4 subgoals).
  - ColorSort-v0 (`sort`):           place 2 cubes into target bins (4 subgoals).
  - ClearAndStack-v0 (`clear_stack`): unstack buried blockers before building a
                                      3-cube tower (4-8 state-dependent subgoals).
  - DrawerOrganize-v0 (`drawer`):    open/close procedural 2-drawer cabinet,
                                      store a cube inside, and stack two cubes
                                      (5-6 multi-skill subgoals).
"""

from __future__ import annotations

import copy
from typing import Any

import gymnasium as gym
import mani_skill.envs  # noqa: F401
from mani_skill.agents.robots import Panda
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.envs.utils import randomization
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import common, sapien_utils
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs.pose import Pose
import numpy as np
import sapien
import torch

COLORS: tuple[str, ...] = ("red", "green", "blue", "yellow")
BIN_COLORS: tuple[str, ...] = ("red", "green", "blue")
DRAWER_COLORS: tuple[str, ...] = ("purple", "orange")
VARIANTS: tuple[str, ...] = ("semantic", "exec", "mixed")

RGBA: dict[str, list[float]] = {
    "red": [0.88, 0.18, 0.18, 1.0],
    "green": [0.18, 0.78, 0.24, 1.0],
    "blue": [0.20, 0.36, 0.90, 1.0],
    "yellow": [0.92, 0.80, 0.18, 1.0],
}
BIN_RGBA: dict[str, list[float]] = {
    k: [v[0] * 0.65, v[1] * 0.65, v[2] * 0.65, 1.0]
    for k, v in RGBA.items()
    if k in BIN_COLORS
}
DRAWER_RGBA: dict[str, list[float]] = {
    "purple": [0.58, 0.22, 0.78, 1.0],
    "orange": [0.95, 0.48, 0.10, 1.0],
}

STACK_VOCAB: list[str] = [f"pick {c} cube" for c in COLORS] + [
    f"stack {a} on {b}" for a in COLORS for b in COLORS if a != b
]
SORT_VOCAB: list[str] = [f"pick {c} cube" for c in COLORS] + [
    f"put {c} in {b} bin" for c in COLORS for b in BIN_COLORS
]
CLEAR_STACK_VOCAB: list[str] = (
    [f"pick {c} cube" for c in COLORS]
    + [f"clear {c} to table" for c in COLORS]
    + [f"stack {a} on {b}" for a in COLORS for b in COLORS if a != b]
)
DRAWER_VOCAB: list[str] = (
    [f"open {d} drawer" for d in DRAWER_COLORS]
    + [f"close {d} drawer" for d in DRAWER_COLORS]
    + [f"pick {c} cube" for c in COLORS]
    + [f"put {c} in {d} drawer" for c in COLORS for d in DRAWER_COLORS]
    + [f"stack {a} on {b}" for a in COLORS for b in COLORS if a != b]
)
NONE_SUBGOAL = "<none>"


class _MultiCubeBaseEnv(BaseEnv):
    """Shared single-arm Panda tabletop base with variant-controlled physics."""

    SUPPORTED_ROBOTS = ["panda"]
    agent: Panda
    vocab: list[str] = []
    slot_names: tuple[str, ...] = COLORS
    extra_state_dim: int = 0
    max_clauses: int = 2
    MAX_EPISODE_STEPS: int = 220
    EXEC_HALF_SIZE: float = 0.016
    EXEC_QPOS_NOISE: float = 0.05
    EXEC_YAW_LIM: float = 0.35
    MIXED_HALF_SIZE: float = 0.017
    MIXED_QPOS_NOISE: float = 0.04
    MIXED_YAW_LIM: float = 0.30
    FRONT_VIEW_EYE: tuple[float, float, float] = (0.46, 0.26, 0.38)
    FRONT_VIEW_TARGET: tuple[float, float, float] = (-0.02, 0.0, 0.05)
    TOP_VIEW_EYE: tuple[float, float, float] = (0.04, 0.0, 0.56)
    TOP_VIEW_TARGET: tuple[float, float, float] = (0.01, 0.0, 0.02)

    def __init__(
        self,
        *args,
        variant: str = "semantic",
        robot_uids: str = "panda",
        **kwargs,
    ):
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant: {variant!r}; expected one of {VARIANTS}")
        self.variant = variant
        self.is_exec = variant == "exec"
        self.is_mixed = variant == "mixed"
        self.hard_exec = self.is_exec or self.is_mixed
        if self.is_exec:
            self.half_size_val = self.EXEC_HALF_SIZE
            self.qpos_noise = self.EXEC_QPOS_NOISE
            self.push_prob = 0.03
        elif self.is_mixed:
            self.half_size_val = self.MIXED_HALF_SIZE
            self.qpos_noise = self.MIXED_QPOS_NOISE
            self.push_prob = 0.025
        else:
            self.half_size_val = 0.020
            self.qpos_noise = 0.015
            self.push_prob = 0.0
        self.push_vel = 0.055
        self.instruction: str = ""
        self.plan: list[str] = []
        self._push_rng = np.random.RandomState(0)
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    @property
    def _default_human_render_camera_configs(self):
        """Dual-view cameras rendered on demand for the VLM supervisor (not in state obs)."""
        front_pose = sapien_utils.look_at(
            eye=list(self.FRONT_VIEW_EYE), target=list(self.FRONT_VIEW_TARGET)
        )
        top_pose = sapien_utils.look_at(
            eye=list(self.TOP_VIEW_EYE), target=list(self.TOP_VIEW_TARGET)
        )
        return [
            CameraConfig(
                uid="front_view",
                pose=front_pose,
                width=384,
                height=384,
                fov=0.95,
                near=0.01,
                far=10.0,
            ),
            CameraConfig(
                uid="top_view",
                pose=top_pose,
                width=384,
                height=384,
                fov=0.95,
                near=0.01,
                far=10.0,
            ),
        ]

    def render_views(
        self, views: tuple[str, ...] = ("front_view", "top_view")
    ) -> dict[str, np.ndarray]:
        """Render requested RGB views on demand as (H, W, 3) uint8 arrays."""
        if not self.scene.can_render():
            raise RuntimeError(
                "Environment was created without rendering (render_backend='none'). "
                "Instantiate with render_backend='auto'|'gpu'|'cpu' to render views."
            )
        self.scene.update_render(
            update_sensors=False, update_human_render_cameras=True
        )
        raw_imgs = self.scene.get_human_render_camera_images()
        out: dict[str, np.ndarray] = {}
        for name in views:
            if name not in raw_imgs:
                raise KeyError(
                    f"Camera view {name!r} not found; available={sorted(raw_imgs.keys())}"
                )
            arr = raw_imgs[name][0].detach().cpu().numpy()
            if arr.dtype != np.uint8:
                arr = np.clip(arr * 255.0 if arr.max() <= 1.0 else arr, 0, 255).astype(
                    np.uint8
                )
            out[name] = np.ascontiguousarray(arr[..., :3])
        return out

    def _load_agent(self, options: dict):
        super()._load_agent(options, sapien.Pose(p=[-0.615, 0, 0]))

    def _make_cube(self, half_size: float, color: list[float], name: str, pose: sapien.Pose):
        builder = self.scene.create_actor_builder()
        builder.add_box_collision(half_size=[half_size] * 3)
        if self.scene.can_render():
            builder.add_box_visual(
                half_size=[half_size] * 3,
                material=sapien.render.RenderMaterial(base_color=color),
            )
        builder.set_initial_pose(pose)
        return builder.build(name=name)

    def _build_cubes(self):
        self.cube_half_size = common.to_tensor(
            [self.half_size_val] * 3, device=self.device
        )
        self.table_scene = TableSceneBuilder(
            env=self, robot_init_qpos_noise=self.qpos_noise
        )
        self.table_scene.build()
        self.cubes = {
            c: self._make_cube(
                half_size=self.half_size_val,
                color=RGBA[c],
                name=f"cube_{c}",
                pose=sapien.Pose(p=[0.5 + 0.1 * i, 0, 0.1]),
            )
            for i, c in enumerate(COLORS)
        }

    def _sample_cube_poses(
        self,
        b: int,
        x_range: tuple[float, float],
        y_range: tuple[float, float],
        active_colors: tuple[str, ...],
        radius_pad: float = 0.028,
    ):
        sampler = randomization.UniformPlacementSampler(
            bounds=[[x_range[0], y_range[0]], [x_range[1], y_range[1]]],
            batch_size=b,
            device=self.device,
        )
        radius = float(np.hypot(self.half_size_val, self.half_size_val) + radius_pad)
        if self.is_exec:
            yaw_lim = self.EXEC_YAW_LIM
        elif self.is_mixed:
            yaw_lim = self.MIXED_YAW_LIM
        else:
            yaw_lim = 0.15
        for idx, c in enumerate(COLORS):
            xyz = torch.zeros((b, 3), device=self.device)
            xyz[:, 2] = self.half_size_val
            if c in active_colors:
                xyz[:, :2] = sampler.sample(radius, 200, verbose=False)
            else:
                xyz[:, 0] = -0.34
                xyz[:, 1] = 0.30 + 0.06 * idx
            qs = randomization.random_quaternions(
                b,
                lock_x=True,
                lock_y=True,
                lock_z=False,
                bounds=(-yaw_lim, yaw_lim),
            )
            self.cubes[c].set_pose(Pose.create_from_pq(p=xyz, q=qs))

    def _push_candidate_colors(self) -> tuple[str, ...]:
        return COLORS[:3] if self.is_exec else COLORS

    def _push_protected_colors(self) -> set[str]:
        return set()

    def _before_control_step(self):
        if self.push_prob <= 0.0 or self._elapsed_steps[0].item() < 5:
            return
        if self._push_rng.rand() >= self.push_prob:
            return
        protected = self._push_protected_colors()
        active_colors = self._push_candidate_colors()
        poses = {c: self.cubes[c].pose.p[0] for c in active_colors}
        candidates = []
        for c, p in poses.items():
            if c in protected or bool(self.agent.is_grasping(self.cubes[c])[0].item()):
                continue
            if p[2].item() > self.half_size_val + 0.006:
                continue
            has_upper = any(
                other != c
                and poses[other][2].item() > self.half_size_val * 2.2
                and float(torch.linalg.norm(poses[other][:2] - p[:2]).item())
                < self.half_size_val * 2.5
                for other in poses
            )
            if not has_upper:
                candidates.append(c)
        if not candidates:
            return
        target = self.cubes[candidates[self._push_rng.randint(len(candidates))]]
        dv = self._push_rng.uniform(-self.push_vel, self.push_vel, size=2)
        vel = torch.tensor(
            [[float(dv[0]), float(dv[1]), 0.0]], device=self.device
        )
        target.set_linear_velocity(vel)

    def _get_obs_extra(self, info: dict) -> dict[str, torch.Tensor]:
        del info
        tcp = self.agent.tcp.pose.p
        extra: dict[str, torch.Tensor] = {
            "tcp_pose": self.agent.tcp.pose.raw_pose,
        }
        if "state" in self.obs_mode:
            for c in COLORS:
                p = self.cubes[c].pose.p
                extra[f"{c}_pose"] = self.cubes[c].pose.raw_pose
                extra[f"tcp_to_{c}"] = p - tcp
        return extra

    def _is_on(self, top_c: str, bot_c: str, require_released: bool = True) -> bool:
        top = self.cubes[top_c]
        bot = self.cubes[bot_c]
        dp = (top.pose.p - bot.pose.p)[0]
        h = self.half_size_val
        xy_ok = float(torch.linalg.norm(dp[:2]).item()) <= np.hypot(h, h) + 0.007
        z_ok = abs(float(dp[2].item()) - 2.0 * h) <= 0.007
        if not (xy_ok and z_ok):
            return False
        if not require_released:
            return True
        released = not bool(self.agent.is_grasping(top)[0].item())
        static = bool(top.is_static(lin_thresh=2e-2, ang_thresh=0.6)[0].item())
        return released and static

    def is_picked(self, color: str) -> bool:
        return bool(self.agent.is_grasping(self.cubes[color])[0].item())

    def grasped_color(self) -> str | None:
        for c in COLORS:
            if bool(self.agent.is_grasping(self.cubes[c])[0].item()):
                return c
        return None

    def progress_stage(self) -> int:
        """Monotone integer progress indicator for failure attribution."""
        z_star, _ = self.oracle_subgoal()
        plan = list(self.plan)
        return plan.index(z_star) if z_star in plan else 0

    def num_progress_stages(self) -> int:
        """Total number of progress stages for per-subgoal competence evaluation."""
        return max(len(self.plan), 1)

    def save_snapshot(self) -> dict[str, Any]:
        return {
            "state_dict": copy.deepcopy(self.get_state_dict()),
            "elapsed_steps": self._elapsed_steps.clone(),
            "instruction": self.instruction,
            "plan": list(self.plan),
            "spec": copy.deepcopy(self._task_spec()),
            "push_rng": copy.deepcopy(self._push_rng.get_state()),
        }

    def load_snapshot(self, snap: dict[str, Any]):
        self._restore_task_spec(snap["spec"])
        self.instruction = snap["instruction"]
        self.plan = list(snap["plan"])
        self._push_rng.set_state(snap["push_rng"])
        state_dict = copy.deepcopy(snap["state_dict"])
        # Drop render-only visual markers (e.g. bin_*, clear_mat_*) when loading
        # a rendered snapshot into a headless cf_env (render_backend='none').
        if isinstance(state_dict, dict) and isinstance(state_dict.get("actors"), dict):
            reg = getattr(self.scene, "state_dict_registry", None)
            valid_actors = (
                set(reg.actors.keys())
                if reg is not None and hasattr(reg, "actors")
                else set(self.scene.actors.keys())
            )
            state_dict["actors"] = {
                k: v for k, v in state_dict["actors"].items() if k in valid_actors
            }
        self.set_state_dict(state_dict)
        self._elapsed_steps = snap["elapsed_steps"].clone()
        self.agent.controller.reset()

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        del obs, action
        return info["success"].float()

    def compute_normalized_dense_reward(
        self, obs: Any, action: torch.Tensor, info: dict
    ):
        del obs, action
        return info["success"].float()

    def _task_spec(self) -> Any:
        raise NotImplementedError

    def _restore_task_spec(self, spec: Any):
        raise NotImplementedError

    def oracle_subgoal(self) -> tuple[str, str]:
        raise NotImplementedError

    def is_subgoal_achieved(self, subgoal: str) -> bool:
        raise NotImplementedError


@register_env("OrderedStack-v0", max_episode_steps=220)
class OrderedStackEnv(_MultiCubeBaseEnv):
    """Stack 3 cubes in instructed order: c1 on c0, then c2 on c1."""

    vocab = STACK_VOCAB

    def __init__(self, *args, **kwargs):
        self.order: tuple[str, str, str] = ("green", "red", "blue")
        super().__init__(*args, **kwargs)

    def _load_scene(self, options: dict):
        del options
        self._build_cubes()

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        del options
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            ep_seed = int(self._episode_seed[0])
            self._push_rng.seed(ep_seed + 17)
            rng = np.random.RandomState(ep_seed)
            if self.is_exec:
                self.order = ("green", "red", "blue")
                self._sample_cube_poses(
                    b, (-0.12, 0.10), (-0.20, 0.20), COLORS[:3]
                )
            elif self.is_mixed:
                perm = rng.choice(COLORS, size=3, replace=False)
                self.order = (str(perm[0]), str(perm[1]), str(perm[2]))
                self._sample_cube_poses(b, (-0.11, 0.09), (-0.19, 0.19), COLORS)
            else:
                perm = rng.choice(COLORS, size=3, replace=False)
                self.order = (str(perm[0]), str(perm[1]), str(perm[2]))
                self._sample_cube_poses(b, (-0.08, 0.08), (-0.16, 0.16), COLORS)
            c0, c1, c2 = self.order
            self.instruction = f"stack {c1} on {c0}, then {c2} on {c1}"
            self.plan = [
                f"pick {c1} cube",
                f"stack {c1} on {c0}",
                f"pick {c2} cube",
                f"stack {c2} on {c1}",
            ]

    def evaluate(self) -> dict[str, torch.Tensor]:
        c0, c1, c2 = self.order
        s1 = self._is_on(c1, c0)
        s2 = s1 and self._is_on(c2, c1)
        return {
            "stage1": torch.tensor([s1], dtype=torch.bool, device=self.device),
            "success": torch.tensor([s2], dtype=torch.bool, device=self.device),
        }

    def oracle_subgoal(self) -> tuple[str, str]:
        c0, c1, c2 = self.order
        held = self.grasped_color()
        if not self._is_on(c1, c0):
            if held == c1:
                return self.plan[1], self.plan[0]
            return self.plan[0], NONE_SUBGOAL
        if not self._is_on(c2, c1):
            if held == c2:
                return self.plan[3], self.plan[2]
            return self.plan[2], self.plan[1]
        return self.plan[3], self.plan[3]

    def is_subgoal_achieved(self, subgoal: str) -> bool:
        parts = subgoal.split()
        if len(parts) == 3 and parts[0] == "pick":
            return self.is_picked(parts[1])
        if len(parts) == 4 and parts[0] == "stack":
            return self._is_on(parts[1], parts[3])
        return False

    def _task_spec(self):
        return self.order

    def _restore_task_spec(self, spec):
        self.order = tuple(spec)


@register_env("ColorSort-v0", max_episode_steps=220)
class ColorSortEnv(_MultiCubeBaseEnv):
    """Sort 2 instructed cubes into instructed target bins in order."""

    vocab = SORT_VOCAB
    EXEC_HALF_SIZE = 0.014
    EXEC_QPOS_NOISE = 0.10
    EXEC_YAW_LIM = 0.55
    MIXED_HALF_SIZE = 0.015
    MIXED_QPOS_NOISE = 0.06
    MIXED_YAW_LIM = 0.40
    BIN_POS: dict[str, tuple[float, float]] = {
        "red": (0.13, -0.15),
        "green": (0.13, 0.00),
        "blue": (0.13, 0.15),
    }

    def __init__(self, *args, **kwargs):
        self.pairs: list[tuple[str, str]] = [("red", "red"), ("green", "green")]
        variant = kwargs.get("variant", "semantic")
        if variant == "exec":
            self.bin_tol = 0.015
        elif variant == "mixed":
            self.bin_tol = 0.018
        else:
            self.bin_tol = 0.036
        self.act_noise = 0.0
        super().__init__(*args, **kwargs)
        if self.is_exec:
            self.push_prob = 0.045
            self.push_vel = 0.075
        elif self.is_mixed:
            self.push_prob = 0.035
            self.push_vel = 0.065

    def _push_protected_colors(self) -> set[str]:
        return {c for c, b in self.pairs if self._is_in_bin(c, b)}

    def step(self, action):
        if self.is_exec and action is not None and self.act_noise > 0.0:
            noise = self._push_rng.normal(0.0, self.act_noise, size=3).astype(np.float32)
            if isinstance(action, torch.Tensor):
                action = action.clone()
                action[..., :3] = torch.clamp(
                    action[..., :3] + torch.from_numpy(noise).to(action.device), -1.0, 1.0
                )
            else:
                a = np.asarray(action, dtype=np.float32).copy()
                if a.ndim == 1:
                    a[:3] = np.clip(a[:3] + noise, -1.0, 1.0)
                else:
                    a[:, :3] = np.clip(a[:, :3] + noise[None, :], -1.0, 1.0)
                action = a
        return super().step(action)

    def _load_scene(self, options: dict):
        del options
        self._build_cubes()
        self.bins = {}
        if self.scene.can_render():
            for b_col, (bx, by) in self.BIN_POS.items():
                builder = self.scene.create_actor_builder()
                mat = sapien.render.RenderMaterial(base_color=BIN_RGBA[b_col])
                rim_mat = sapien.render.RenderMaterial(base_color=RGBA[b_col])
                builder.add_box_visual(half_size=[0.042, 0.042, 0.002], material=mat)
                # Visual-only perimeter rim (no collision) for crisp VLM bin visibility.
                for px, py, hx, hy in (
                    (0.042, 0.0, 0.003, 0.045),
                    (-0.042, 0.0, 0.003, 0.045),
                    (0.0, 0.042, 0.045, 0.003),
                    (0.0, -0.042, 0.045, 0.003),
                ):
                    builder.add_box_visual(
                        pose=sapien.Pose(p=[px, py, 0.004]),
                        half_size=[hx, hy, 0.004],
                        material=rim_mat,
                    )
                builder.set_initial_pose(sapien.Pose(p=[bx, by, 0.002]))
                self.bins[b_col] = builder.build_kinematic(name=f"bin_{b_col}")

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        del options
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            for b_col, (bx, by) in self.BIN_POS.items():
                if b_col in self.bins:
                    self.bins[b_col].set_pose(sapien.Pose(p=[bx, by, 0.002]))
            ep_seed = int(self._episode_seed[0])
            self._push_rng.seed(ep_seed + 31)
            rng = np.random.RandomState(ep_seed)
            if self.is_exec:
                self.pairs = [("red", "red"), ("green", "green")]
                self._sample_cube_poses(
                    b, (-0.22, 0.02), (-0.25, 0.25), COLORS[:3]
                )
            elif self.is_mixed:
                cubes = rng.choice(COLORS, size=2, replace=False)
                bins = rng.choice(BIN_COLORS, size=2, replace=False)
                self.pairs = [(str(cubes[0]), str(bins[0])), (str(cubes[1]), str(bins[1]))]
                self._sample_cube_poses(
                    b, (-0.20, 0.02), (-0.23, 0.23), COLORS
                )
            else:
                cubes = rng.choice(COLORS, size=2, replace=False)
                bins = rng.choice(BIN_COLORS, size=2, replace=False)
                self.pairs = [(str(cubes[0]), str(bins[0])), (str(cubes[1]), str(bins[1]))]
                self._sample_cube_poses(
                    b, (-0.11, 0.02), (-0.16, 0.16), COLORS
                )
            (c1, b1), (c2, b2) = self.pairs
            self.instruction = (
                f"put {c1} cube in {b1} bin, then {c2} cube in {b2} bin"
            )
            self.plan = [
                f"pick {c1} cube",
                f"put {c1} in {b1} bin",
                f"pick {c2} cube",
                f"put {c2} in {b2} bin",
            ]

    def _is_in_bin(self, cube_c: str, bin_c: str) -> bool:
        cube = self.cubes[cube_c]
        p = cube.pose.p[0]
        bx, by = self.BIN_POS[bin_c]
        xy = float(np.hypot(float(p[0].item()) - bx, float(p[1].item()) - by))
        z_ok = float(p[2].item()) <= self.half_size_val + 0.008
        if not (xy <= self.bin_tol and z_ok):
            return False
        released = not bool(self.agent.is_grasping(cube)[0].item())
        static = bool(cube.is_static(lin_thresh=2e-2, ang_thresh=0.6)[0].item())
        return released and static

    def evaluate(self) -> dict[str, torch.Tensor]:
        (c1, b1), (c2, b2) = self.pairs
        s1 = self._is_in_bin(c1, b1)
        s2 = s1 and self._is_in_bin(c2, b2)
        return {
            "stage1": torch.tensor([s1], dtype=torch.bool, device=self.device),
            "success": torch.tensor([s2], dtype=torch.bool, device=self.device),
        }

    def oracle_subgoal(self) -> tuple[str, str]:
        (c1, b1), (c2, b2) = self.pairs
        held = self.grasped_color()
        if not self._is_in_bin(c1, b1):
            if held == c1:
                return self.plan[1], self.plan[0]
            return self.plan[0], NONE_SUBGOAL
        if not self._is_in_bin(c2, b2):
            if held == c2:
                return self.plan[3], self.plan[2]
            return self.plan[2], self.plan[1]
        return self.plan[3], self.plan[3]

    def is_subgoal_achieved(self, subgoal: str) -> bool:
        parts = subgoal.split()
        if len(parts) == 3 and parts[0] == "pick":
            return self.is_picked(parts[1])
        if len(parts) == 5 and parts[0] == "put":
            return self._is_in_bin(parts[1], parts[3])
        return False

    def _task_spec(self):
        return list(self.pairs)

    def _restore_task_spec(self, spec):
        self.pairs = [tuple(p) for p in spec]


def resolve_clear_stack_subgoal(
    order: tuple[str, str, str],
    held: str | None,
    is_on_fn,
    blocker_above_fn,
    count_blockers_fn=None,
    is_s1_on_fn=None,
) -> tuple[str, str, int]:
    """Pure Markovian planner for ClearAndStack-v0.

    Returns (z_star, prev_z, progress_stage) where progress_stage in [0..10] is
    strictly monotone across 0, 1, or 2 blockers and keeps `clear <held> to table`
    active once a blocker is lifted off its base cube.
    """
    c0, c1, c2 = order
    s1 = bool((is_s1_on_fn or is_on_fn)(c1, c0))
    if not s1:
        b0 = blocker_above_fn(c0, ignore={c1})
        b1 = blocker_above_fn(c1, ignore=set())
        if count_blockers_fn is not None:
            n_b = min(int(count_blockers_fn(c0, ignore={c1})) + int(count_blockers_fn(c1, ignore=set())), 2)
        else:
            n_b = int(b0 is not None) + int(b1 is not None and b1 != b0)

        # If holding any cube other than c1 (or holding c1 while c0 is blocked),
        # finish clearing it to the table first (keeps clear active after lift!).
        if held is not None and (held != c1 or b0 is not None):
            stage = max(0, (2 - n_b) * 2 - 1)
            return f"clear {held} to table", f"pick {held} cube", stage

        blocker = b0 if b0 is not None else b1
        if blocker is not None:
            stage = (2 - n_b) * 2
            return f"pick {blocker} cube", NONE_SUBGOAL, stage

        if held == c1:
            return f"stack {c1} on {c0}", f"pick {c1} cube", 5
        return f"pick {c1} cube", NONE_SUBGOAL, 4

    s2 = bool(is_on_fn(c2, c1))
    if not s2:
        b1 = blocker_above_fn(c1, ignore={c2})
        b2 = blocker_above_fn(c2, ignore=set())
        n_b2 = min(int(b1 is not None) + int(b2 is not None and b2 != b1), 1)

        if held is not None and (held != c2 or b1 is not None):
            stage = 7 if n_b2 == 0 else 6
            return f"clear {held} to table", f"pick {held} cube", stage

        blocker = b1 if b1 is not None else b2
        if blocker is not None:
            return f"pick {blocker} cube", f"stack {c1} on {c0}", 6

        if held == c2:
            return f"stack {c2} on {c1}", f"pick {c2} cube", 9
        return f"pick {c2} cube", f"stack {c1} on {c0}", 8

    return f"stack {c2} on {c1}", f"stack {c2} on {c1}", 10


@register_env("ClearAndStack-v0", max_episode_steps=380)
class ClearAndStackEnv(_MultiCubeBaseEnv):
    """Unstack buried blocker cubes if needed, then build a 3-cube stack.

    Forces pi_h to inspect physical cube state s_t (which cubes are buried) in
    addition to the instruction g, yielding conditional 4-8 subgoal horizons.
    """

    vocab = CLEAR_STACK_VOCAB
    MAX_EPISODE_STEPS: int = 380
    EXEC_QPOS_NOISE: float = 0.09
    EXEC_YAW_LIM: float = 0.50
    MIXED_QPOS_NOISE: float = 0.07
    MIXED_YAW_LIM: float = 0.45
    CLEAR_SPOTS: tuple[tuple[float, float], ...] = (
        (-0.04, -0.20),
        (-0.04, 0.20),
        (-0.13, -0.20),
        (-0.13, 0.20),
        (0.05, -0.20),
        (0.05, 0.20),
    )

    def __init__(self, *args, **kwargs):
        self.order: tuple[str, str, str] = ("green", "red", "blue")
        self.init_stacks: list[tuple[str, str]] = [("green", "yellow")]
        super().__init__(*args, **kwargs)
        # Scale per-step push probability for the longer 6-8 subgoal horizon.
        if self.is_exec:
            self.push_prob = 0.032
            self.push_vel = 0.062
        elif self.is_mixed:
            self.push_prob = 0.025
            self.push_vel = 0.055

    def _push_candidate_colors(self) -> tuple[str, ...]:
        return COLORS

    def _load_scene(self, options: dict):
        del options
        self._build_cubes()
        self.clear_mats = []
        if self.scene.can_render():
            for idx, (cx, cy) in enumerate(self.CLEAR_SPOTS[:2]):
                builder = self.scene.create_actor_builder()
                builder.add_box_visual(
                    half_size=[0.042, 0.042, 0.0015],
                    material=sapien.render.RenderMaterial(
                        base_color=[0.78, 0.78, 0.80, 1.0]
                    ),
                )
                builder.set_initial_pose(sapien.Pose(p=[cx, cy, 0.0015]))
                self.clear_mats.append(builder.build_kinematic(name=f"clear_mat_{idx}"))

    def _place_cube_on_cube(self, b: int, top_c: str, bot_c: str, yaw_lim: float):
        bot_p = self.cubes[bot_c].pose.p.clone()
        top_p = bot_p.clone()
        top_p[:, 2] = bot_p[:, 2] + 2.0 * self.half_size_val + 0.001
        qs = randomization.random_quaternions(
            b,
            lock_x=True,
            lock_y=True,
            lock_z=False,
            bounds=(-yaw_lim * 0.5, yaw_lim * 0.5),
        )
        self.cubes[top_c].set_pose(Pose.create_from_pq(p=top_p, q=qs))

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        del options
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            ep_seed = int(self._episode_seed[0])
            self._push_rng.seed(ep_seed + 41)
            rng = np.random.RandomState(ep_seed)

            if self.is_exec:
                self.order = ("green", "red", "blue")
                self.init_stacks = [("green", "yellow")]
                x_range, y_range = (-0.14, 0.10), (-0.21, 0.21)
                yaw_lim = self.EXEC_YAW_LIM
            else:
                perm = rng.choice(COLORS, size=4, replace=False)
                c0, c1, c2, distractor = (str(x) for x in perm)
                self.order = (c0, c1, c2)
                # ~75% of episodes have 1-2 blockers requiring state-dependent
                # clearing; ~25% start flat so pi_h cannot blindly emit clear.
                u_draw = float(rng.rand())
                if u_draw < 0.25:
                    self.init_stacks = []
                elif u_draw < 0.70:
                    # Single blocker resting on c0, c1, or c2.
                    target_bot = str(rng.choice([c0, c1, c2]))
                    self.init_stacks = [(target_bot, distractor)]
                else:
                    # Two-stage precondition: distractor on c0/c1, and c2 on c1/c0
                    # (never pre-solving c1 on c0).
                    if rng.rand() < 0.5:
                        self.init_stacks = [(c0, distractor), (c1, c2)]
                    else:
                        self.init_stacks = [(c1, distractor), (c0, c2)]
                if self.is_mixed:
                    x_range, y_range = (-0.13, 0.10), (-0.19, 0.19)
                    yaw_lim = self.MIXED_YAW_LIM
                else:
                    x_range, y_range = (-0.09, 0.09), (-0.14, 0.14)
                    yaw_lim = 0.15

            top_cubes = {top for _, top in self.init_stacks}
            base_colors = tuple(c for c in COLORS if c not in top_cubes)
            self._sample_cube_poses(b, x_range, y_range, base_colors, radius_pad=0.020)
            for bot_c, top_c in self.init_stacks:
                self._place_cube_on_cube(b, top_c, bot_c, yaw_lim)

            c0, c1, c2 = self.order
            self.instruction = f"stack {c1} on {c0}, then {c2} on {c1}"
            self.plan = [
                f"pick {c1} cube",
                f"stack {c1} on {c0}",
                f"pick {c2} cube",
                f"stack {c2} on {c1}",
            ]

    def _physically_above(self, top_c: str, bot_c: str) -> bool:
        if top_c == bot_c:
            return False
        top = self.cubes[top_c]
        bot = self.cubes[bot_c]
        dp = (top.pose.p - bot.pose.p)[0]
        h = self.half_size_val
        xy_ok = float(torch.linalg.norm(dp[:2]).item()) <= np.hypot(h, h) + 0.010
        dz = float(dp[2].item())
        z_ok = (1.35 * h) <= dz <= (2.75 * h)
        return xy_ok and z_ok

    def _stack_above(self, base_c: str, ignore: set[str] | None = None) -> list[str]:
        """Return chain of cubes stacked above base_c (bottom-to-top)."""
        ignore = ignore or set()
        curr = base_c
        visited = {base_c}
        chain: list[str] = []
        while True:
            above = None
            for cand in COLORS:
                if cand in visited or cand in ignore:
                    continue
                if self._physically_above(cand, curr):
                    above = cand
                    break
            if above is None:
                return chain
            visited.add(above)
            chain.append(above)
            curr = above

    def _blocker_above(self, base_c: str, ignore: set[str] | None = None) -> str | None:
        """Return topmost cube stacked above base_c, ignoring specified colors."""
        chain = self._stack_above(base_c, ignore=ignore)
        return chain[-1] if chain else None

    def _count_blockers(self, base_c: str, ignore: set[str] | None = None) -> int:
        return len(self._stack_above(base_c, ignore=ignore))

    def is_clear_on_table(self, color: str) -> bool:
        cube = self.cubes[color]
        p = cube.pose.p[0]
        h = self.half_size_val
        if float(p[2].item()) > h + 0.008:
            return False
        for other in COLORS:
            if other == color:
                continue
            op = self.cubes[other].pose.p[0]
            if float(torch.linalg.norm(p[:2] - op[:2]).item()) < 2.5 * h:
                return False
        released = not bool(self.agent.is_grasping(cube)[0].item())
        static = bool(cube.is_static(lin_thresh=2e-2, ang_thresh=0.6)[0].item())
        return released and static

    def clear_target_pos(self, color: str) -> np.ndarray:
        """Pick deterministic free staging spot on table away from other cubes."""
        other_xy = [
            self.cubes[c].pose.p[0, :2].cpu().numpy()
            for c in COLORS
            if c != color
        ]
        for sx, sy in self.CLEAR_SPOTS:
            spot = np.array([sx, sy], dtype=np.float32)
            if all(float(np.linalg.norm(spot - o)) >= 0.075 for o in other_xy):
                return np.array([sx, sy, self.half_size_val + 0.004], dtype=np.float32)
        sx, sy = self.CLEAR_SPOTS[0]
        return np.array([sx, sy, self.half_size_val + 0.004], dtype=np.float32)

    def _is_supported_on(self, top_c: str, bot_c: str) -> bool:
        """Geometry + released check without velocity gate so settling c2 doesn't flicker s1."""
        return self._is_on(top_c, bot_c, require_released=False) and not self.is_picked(top_c)

    def evaluate(self) -> dict[str, torch.Tensor]:
        c0, c1, c2 = self.order
        s1 = self._is_on(c1, c0)
        s2 = s1 and self._is_on(c2, c1)
        return {
            "stage1": torch.tensor([s1], dtype=torch.bool, device=self.device),
            "success": torch.tensor([s2], dtype=torch.bool, device=self.device),
        }

    def oracle_subgoal(self) -> tuple[str, str]:
        z_star, prev_z, _ = resolve_clear_stack_subgoal(
            self.order,
            self.grasped_color(),
            self._is_on,
            self._blocker_above,
            self._count_blockers,
            is_s1_on_fn=self._is_supported_on,
        )
        return z_star, prev_z

    def progress_stage(self) -> int:
        _, _, stage = resolve_clear_stack_subgoal(
            self.order,
            self.grasped_color(),
            self._is_on,
            self._blocker_above,
            self._count_blockers,
            is_s1_on_fn=self._is_supported_on,
        )
        return stage

    def num_progress_stages(self) -> int:
        return 10

    def is_subgoal_achieved(self, subgoal: str) -> bool:
        parts = subgoal.split()
        if len(parts) == 3 and parts[0] == "pick":
            return self.is_picked(parts[1])
        if len(parts) == 4 and parts[0] == "stack":
            return self._is_on(parts[1], parts[3])
        if len(parts) == 4 and parts[0] == "clear":
            return self.is_clear_on_table(parts[1])
        return False

    def _task_spec(self):
        return {"order": self.order, "init_stacks": list(self.init_stacks)}

    def _restore_task_spec(self, spec):
        self.order = tuple(spec["order"])
        self.init_stacks = [tuple(p) for p in spec["init_stacks"]]


def resolve_drawer_organize_subgoal(
    store_pair: tuple[str, str],
    stack_pair: tuple[str, str],
    held: str | None,
    is_drawer_open_fn,
    is_drawer_closed_fn,
    is_in_drawer_fn,
    is_on_fn,
) -> tuple[str, str, int]:
    """Pure Markovian planner for DrawerOrganize-v0.

    Returns (z_star, prev_z, progress_stage) where progress_stage in [0..6].
    """
    c1, d1 = store_pair
    c2, c3 = stack_pair

    if not is_in_drawer_fn(c1, d1):
        if not is_drawer_open_fn(d1):
            return f"open {d1} drawer", NONE_SUBGOAL, 0
        if held == c1:
            return f"put {c1} in {d1} drawer", f"pick {c1} cube", 2
        return f"pick {c1} cube", f"open {d1} drawer", 1

    if not is_drawer_closed_fn(d1):
        return f"close {d1} drawer", f"put {c1} in {d1} drawer", 3

    if not is_on_fn(c2, c3):
        if held == c2:
            return f"stack {c2} on {c3}", f"pick {c2} cube", 5
        return f"pick {c2} cube", f"close {d1} drawer", 4

    return f"stack {c2} on {c3}", f"stack {c2} on {c3}", 6


@register_env("DrawerOrganize-v0", max_episode_steps=380)
class DrawerOrganizeEnv(_MultiCubeBaseEnv):
    """Procedural 2-drawer articulated cabinet + cube storage and stacking.

    Instruction: "store <c1> cube in <d1> drawer, then stack <c2> on <c3>".
    Combines prismatic drawer opening/closing with pick-and-place and stacking
    using the same 4-DoF top-down Panda controller.
    """

    vocab = DRAWER_VOCAB
    MAX_EPISODE_STEPS: int = 380
    EXEC_HALF_SIZE: float = 0.015
    EXEC_QPOS_NOISE: float = 0.07
    EXEC_YAW_LIM: float = 0.50
    MIXED_HALF_SIZE: float = 0.015
    MIXED_QPOS_NOISE: float = 0.07
    MIXED_YAW_LIM: float = 0.45
    # View drawers from the robot (-X) front-side so colored fronts/handles are visible.
    FRONT_VIEW_EYE: tuple[float, float, float] = (-0.36, 0.44, 0.42)
    FRONT_VIEW_TARGET: tuple[float, float, float] = (0.02, 0.0, 0.06)
    TOP_VIEW_EYE: tuple[float, float, float] = (-0.02, 0.0, 0.68)
    TOP_VIEW_TARGET: tuple[float, float, float] = (-0.02, 0.0, 0.02)
    slot_names: tuple[str, ...] = (
        *COLORS,
        "purple_handle",
        "orange_handle",
        "purple_interior",
        "orange_interior",
    )
    extra_state_dim: int = 2
    CABINET_X: float = 0.20
    DRAWER_Y: dict[str, float] = {"purple": -0.10, "orange": 0.10}
    DRAWER_LIMIT: float = 0.14
    OPEN_THRESH: float = 0.095
    CLOSED_THRESH: float = 0.025
    HANDLE_LOCAL_X: float = -0.115
    HANDLE_LOCAL_Z: float = 0.042
    DROP_LOCAL_X: float = -0.015
    FLOOR_TOP_Z: float = 0.012

    def __init__(self, *args, **kwargs):
        self.store_pair: tuple[str, str] = ("red", "purple")
        self.stack_pair: tuple[str, str] = ("green", "blue")
        self.init_open_drawers: dict[str, float] = {"purple": 0.0, "orange": 0.0}
        self._drawer_joint_idx: dict[str, int] = {"purple": 0, "orange": 1}
        variant = kwargs.get("variant", "semantic")
        if variant == "exec":
            self.drawer_drop_tol = 0.064
        elif variant == "mixed":
            self.drawer_drop_tol = 0.064
        else:
            self.drawer_drop_tol = 0.068
        super().__init__(*args, **kwargs)
        if self.is_exec:
            self.push_prob = 0.035
            self.push_vel = 0.065
        elif self.is_mixed:
            self.push_prob = 0.032
            self.push_vel = 0.062

    def _push_candidate_colors(self) -> tuple[str, ...]:
        return COLORS

    def _push_protected_colors(self) -> set[str]:
        return {
            c
            for c in COLORS
            if any(self._is_in_drawer(c, d, require_released=False) for d in DRAWER_COLORS)
        }

    def _add_link_box(
        self,
        link_builder,
        center: list[float],
        half_size: list[float],
        color: list[float],
        density: float = 200.0,
    ):
        pose = sapien.Pose(p=center)
        link_builder.add_box_collision(
            pose=pose, half_size=half_size, density=density
        )
        if self.scene.can_render():
            link_builder.add_box_visual(
                pose=pose,
                half_size=half_size,
                material=sapien.render.RenderMaterial(base_color=color),
            )

    def _build_cabinet(self):
        builder = self.scene.create_articulation_builder()
        builder.disable_self_collisions = True
        builder.initial_pose = sapien.Pose(p=[self.CABINET_X, 0.0, 0.0])

        shell_col = [0.25, 0.25, 0.28, 1.0]
        base = builder.create_link_builder(parent=None)
        base.set_name("cabinet_base")
        # Back wall, left/center/right side walls, and roof slab covering x=[0.105, 0.295].
        self._add_link_box(base, [0.095, 0.0, 0.048], [0.008, 0.205, 0.048], shell_col)
        self._add_link_box(base, [0.0, -0.197, 0.048], [0.095, 0.008, 0.048], shell_col)
        self._add_link_box(base, [0.0, 0.0, 0.048], [0.095, 0.008, 0.048], shell_col)
        self._add_link_box(base, [0.0, 0.197, 0.048], [0.095, 0.008, 0.048], shell_col)
        self._add_link_box(base, [0.0, 0.0, 0.090], [0.095, 0.205, 0.006], shell_col)

        damping = 16.0 if self.is_exec else (12.0 if self.is_mixed else 8.0)
        tray_col = [0.76, 0.74, 0.70, 1.0]
        for d in DRAWER_COLORS:
            y_bay = self.DRAWER_Y[d]
            link = builder.create_link_builder(parent=base)
            link.set_name(f"drawer_{d}")
            link.set_joint_name(f"drawer_{d}_joint")
            # Rotate joint +X axis by pi around Z so positive q slides toward -X (Panda).
            q_rot = [0.0, 0.0, 0.0, 1.0]
            link.set_joint_properties(
                type="prismatic",
                limits=[[0.0, self.DRAWER_LIMIT]],
                pose_in_parent=sapien.Pose(p=[0.0, y_bay, 0.0], q=q_rot),
                pose_in_child=sapien.Pose(p=[0.0, 0.0, 0.0], q=q_rot),
                friction=0.25 if self.hard_exec else 0.10,
                damping=damping,
            )
            # Tray floor + side/back walls.
            self._add_link_box(link, [0.0, 0.0, 0.006], [0.075, 0.078, 0.006], tray_col)
            self._add_link_box(link, [0.0, -0.074, 0.030], [0.075, 0.005, 0.024], tray_col)
            self._add_link_box(link, [0.0, 0.074, 0.030], [0.075, 0.005, 0.024], tray_col)
            self._add_link_box(link, [0.070, 0.0, 0.030], [0.005, 0.078, 0.024], tray_col)
            # Color-coded front panel + stem + top-down graspable square knob handle.
            d_col = DRAWER_RGBA[d]
            self._add_link_box(link, [-0.075, 0.0, 0.035], [0.008, 0.080, 0.032], d_col)
            self._add_link_box(
                link, [-0.095, 0.0, self.HANDLE_LOCAL_Z], [0.012, 0.008, 0.008], d_col
            )
            self._add_link_box(
                link,
                [self.HANDLE_LOCAL_X, 0.0, self.HANDLE_LOCAL_Z],
                [0.016, 0.016, 0.020],
                d_col,
            )

        self.cabinet = builder.build(name="drawer_cabinet", fix_root_link=True)
        self._drawer_joint_idx = {}
        for idx, j in enumerate(self.cabinet.active_joints):
            for d in DRAWER_COLORS:
                if f"drawer_{d}" in j.name:
                    self._drawer_joint_idx[d] = idx
        if len(self._drawer_joint_idx) != len(DRAWER_COLORS):
            self._drawer_joint_idx = {d: i for i, d in enumerate(DRAWER_COLORS)}

    def _load_scene(self, options: dict):
        del options
        self._build_cubes()
        self._build_cabinet()

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        del options
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            ep_seed = int(self._episode_seed[0])
            self._push_rng.seed(ep_seed + 53)
            rng = np.random.RandomState(ep_seed)

            if self.is_exec:
                self.store_pair = ("red", "purple")
                self.stack_pair = ("green", "blue")
                self.init_open_drawers = {"purple": 0.0, "orange": 0.0}
                self._sample_cube_poses(b, (-0.27, -0.09), (-0.25, 0.25), COLORS, radius_pad=0.018)
            else:
                perm = rng.choice(COLORS, size=3, replace=False)
                c1, c2, c3 = str(perm[0]), str(perm[1]), str(perm[2])
                d1 = str(rng.choice(DRAWER_COLORS))
                self.store_pair = (c1, d1)
                self.stack_pair = (c2, c3)
                # Randomly pre-open each drawer with p=0.35 so pi_h must inspect
                # drawer state to decide whether `open <d> drawer` is needed.
                self.init_open_drawers = {
                    d: (0.125 if rng.rand() < 0.35 else 0.0) for d in DRAWER_COLORS
                }
                if self.is_mixed:
                    self._sample_cube_poses(
                        b, (-0.27, -0.09), (-0.25, 0.25), COLORS, radius_pad=0.018
                    )
                else:
                    self._sample_cube_poses(
                        b, (-0.23, -0.09), (-0.22, 0.22), COLORS, radius_pad=0.018
                    )

            q0 = torch.zeros((b, len(DRAWER_COLORS)), device=self.device)
            for d, val in self.init_open_drawers.items():
                q0[:, self._drawer_joint_idx[d]] = val
            self.cabinet.set_qpos(q0)
            self.cabinet.set_qvel(torch.zeros_like(q0))

            c1, d1 = self.store_pair
            c2, c3 = self.stack_pair
            self.instruction = f"store {c1} cube in {d1} drawer, then stack {c2} on {c3}"
            self.plan = [
                f"open {d1} drawer",
                f"pick {c1} cube",
                f"put {c1} in {d1} drawer",
                f"close {d1} drawer",
                f"pick {c2} cube",
                f"stack {c2} on {c3}",
            ]

    def drawer_qpos(self, drawer: str) -> float:
        idx = self._drawer_joint_idx[drawer]
        return float(self.cabinet.get_qpos()[0, idx].item())

    def drawer_closed_handle_x(self) -> float:
        return self.CABINET_X + self.HANDLE_LOCAL_X

    def drawer_handle_pos(self, drawer: str) -> np.ndarray:
        q = self.drawer_qpos(drawer)
        return np.array(
            [self.CABINET_X - q + self.HANDLE_LOCAL_X, self.DRAWER_Y[drawer], self.HANDLE_LOCAL_Z],
            dtype=np.float32,
        )

    def drawer_drop_pos(self, drawer: str) -> np.ndarray:
        q = self.drawer_qpos(drawer)
        return np.array(
            [
                self.CABINET_X - q + self.DROP_LOCAL_X,
                self.DRAWER_Y[drawer],
                self.FLOOR_TOP_Z + self.half_size_val + 0.008,
            ],
            dtype=np.float32,
        )

    def _drawer_slot_pose_tensor(self, drawer: str, local_x: float, local_z: float) -> torch.Tensor:
        idx = self._drawer_joint_idx[drawer]
        q = self.cabinet.get_qpos()[:, idx]
        b = q.shape[0]
        pose = torch.zeros((b, 7), device=self.device, dtype=torch.float32)
        pose[:, 0] = self.CABINET_X - q + local_x
        pose[:, 1] = self.DRAWER_Y[drawer]
        pose[:, 2] = local_z
        pose[:, 3] = 1.0  # identity quaternion [w=1, x=0, y=0, z=0]
        return pose

    def _get_obs_extra(self, info: dict) -> dict[str, torch.Tensor]:
        extra = super()._get_obs_extra(info)
        if "state" in self.obs_mode:
            tcp = self.agent.tcp.pose.p
            for d in DRAWER_COLORS:
                hp = self._drawer_slot_pose_tensor(d, self.HANDLE_LOCAL_X, self.HANDLE_LOCAL_Z)
                extra[f"{d}_handle_pose"] = hp
                extra[f"tcp_to_{d}_handle"] = hp[:, :3] - tcp
            for d in DRAWER_COLORS:
                ip = self._drawer_slot_pose_tensor(
                    d, self.DROP_LOCAL_X, self.FLOOR_TOP_Z + self.half_size_val
                )
                extra[f"{d}_interior_pose"] = ip
                extra[f"tcp_to_{d}_interior"] = ip[:, :3] - tcp
            q_ordered = torch.stack(
                [self.cabinet.get_qpos()[:, self._drawer_joint_idx[d]] for d in DRAWER_COLORS],
                dim=-1,
            )
            extra["drawer_qpos"] = q_ordered
        return extra

    def is_drawer_open(self, drawer: str) -> bool:
        return self.drawer_qpos(drawer) >= self.OPEN_THRESH

    def is_drawer_closed(self, drawer: str) -> bool:
        return self.drawer_qpos(drawer) <= self.CLOSED_THRESH

    def _is_in_drawer(self, cube_c: str, drawer: str, require_released: bool = True) -> bool:
        cube = self.cubes[cube_c]
        p = cube.pose.p[0]
        q = self.drawer_qpos(drawer)
        dx = float(p[0].item()) - (self.CABINET_X - q)
        dy = float(p[1].item()) - self.DRAWER_Y[drawer]
        z = float(p[2].item())
        if not (
            abs(dx) <= self.drawer_drop_tol
            and abs(dy) <= self.drawer_drop_tol
            and z <= self.FLOOR_TOP_Z + self.half_size_val + 0.015
        ):
            return False
        if not require_released:
            return True
        released = not bool(self.agent.is_grasping(cube)[0].item())
        static = bool(cube.is_static(lin_thresh=4e-2, ang_thresh=0.8)[0].item())
        return released and static

    def evaluate(self) -> dict[str, torch.Tensor]:
        c1, d1 = self.store_pair
        c2, c3 = self.stack_pair
        s1 = self._is_in_drawer(c1, d1) and self.is_drawer_closed(d1)
        s2 = s1 and self._is_on(c2, c3)
        return {
            "stage1": torch.tensor([s1], dtype=torch.bool, device=self.device),
            "success": torch.tensor([s2], dtype=torch.bool, device=self.device),
        }

    def _is_in_drawer_released(self, cube_c: str, drawer: str) -> bool:
        """Geometry + released check without velocity gate so closing the drawer doesn't flicker."""
        return self._is_in_drawer(cube_c, drawer, require_released=False) and not self.is_picked(cube_c)

    def oracle_subgoal(self) -> tuple[str, str]:
        z_star, prev_z, _ = resolve_drawer_organize_subgoal(
            self.store_pair,
            self.stack_pair,
            self.grasped_color(),
            self.is_drawer_open,
            self.is_drawer_closed,
            self._is_in_drawer_released,
            self._is_on,
        )
        return z_star, prev_z

    def progress_stage(self) -> int:
        _, _, stage = resolve_drawer_organize_subgoal(
            self.store_pair,
            self.stack_pair,
            self.grasped_color(),
            self.is_drawer_open,
            self.is_drawer_closed,
            self._is_in_drawer_released,
            self._is_on,
        )
        return stage

    def num_progress_stages(self) -> int:
        return 6

    def is_subgoal_achieved(self, subgoal: str) -> bool:
        parts = subgoal.split()
        if len(parts) == 3 and parts[0] == "open" and parts[2] == "drawer":
            return self.is_drawer_open(parts[1])
        if len(parts) == 3 and parts[0] == "close" and parts[2] == "drawer":
            return self.is_drawer_closed(parts[1])
        if len(parts) == 3 and parts[0] == "pick":
            return self.is_picked(parts[1])
        if len(parts) == 5 and parts[0] == "put" and parts[4] == "drawer":
            return self._is_in_drawer(parts[1], parts[3])
        if len(parts) == 4 and parts[0] == "stack":
            return self._is_on(parts[1], parts[3])
        return False

    def _task_spec(self):
        return {
            "store_pair": self.store_pair,
            "stack_pair": self.stack_pair,
            "init_open_drawers": dict(self.init_open_drawers),
        }

    def _restore_task_spec(self, spec):
        self.store_pair = tuple(spec["store_pair"])
        self.stack_pair = tuple(spec["stack_pair"])
        self.init_open_drawers = dict(spec["init_open_drawers"])


def get_max_steps(env) -> int:
    """Return authoritative max episode steps even when gym spec omits it."""
    spec = getattr(env, "spec", None)
    spec_steps = getattr(spec, "max_episode_steps", None) if spec is not None else None
    if spec_steps is not None:
        return int(spec_steps)
    limit = getattr(env, "_max_episode_steps", None)
    if limit is not None:
        return int(limit)
    u = getattr(env, "unwrapped", env)
    return int(getattr(u, "MAX_EPISODE_STEPS", 220))


TASK_IDS = {
    "stack": "OrderedStack-v0",
    "sort": "ColorSort-v0",
    "clear_stack": "ClearAndStack-v0",
    "drawer": "DrawerOrganize-v0",
}


def make_env(
    task: str,
    variant: str = "semantic",
    sim_backend: str = "physx_cpu",
    render_backend: str = "none",
    render_mode: str | None = None,
) -> BaseEnv:
    """Instantiate a single-arm Panda environment in state/delta-EE mode.

    When `render_backend='auto'`, attempts GPU rendering first and falls back
    to SAPIEN CPU rendering if headless Vulkan/EGL is unavailable.
    """
    env_id = TASK_IDS.get(task, task)
    backends = ("gpu", "cpu") if render_backend == "auto" else (render_backend,)
    last_err: Exception | None = None
    for rb in backends:
        rm = render_mode
        if rm is None and rb not in ("none", None):
            rm = "rgb_array"
        try:
            kwargs: dict[str, Any] = dict(
                num_envs=1,
                obs_mode="state",
                control_mode="pd_ee_delta_pos",
                sim_backend=sim_backend,
                render_backend=rb,
                variant=variant,
            )
            if rm is not None:
                kwargs["render_mode"] = rm
            return gym.make(env_id, **kwargs)
        except Exception as err:
            last_err = err
            if render_backend != "auto":
                raise
    raise RuntimeError(f"Failed to initialize env {env_id!r} with render_backend={render_backend!r}: {last_err}") from last_err
