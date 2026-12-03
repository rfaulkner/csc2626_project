"""Language and closed-loop pick-and-place action oracles for ManiSkill3 tasks.

Supports mid-episode takeovers from arbitrary states, including releasing a
wrongly grasped cube and re-grasping if a cube is dropped mid-place.
"""

from __future__ import annotations

import numpy as np


class LanguageOracle:
    """Returns ground-truth subgoal z* (optionally corrupted with prob noise_p)."""

    def __init__(self, vocab: list[str], noise_p: float = 0.0, seed: int = 0):
        self.vocab = vocab
        self.noise_p = noise_p
        self.rng = np.random.RandomState(seed)

    def query(self, env) -> str:
        z_star, _ = env.unwrapped.oracle_subgoal()
        if self.noise_p > 0.0 and self.rng.rand() < self.noise_p:
            others = [z for z in self.vocab if z != z_star]
            return str(self.rng.choice(others))
        return z_star


class ScriptedPickPlaceExpert:
    """Closed-loop Cartesian PD expert in pd_ee_delta_pos ([-1, 1]^4)."""

    def __init__(self, gain: float = 7.5, max_step: float = 0.45):
        self.gain = gain
        self.max_step = max_step
        self._close_hold = 0
        self._release_hold = 0
        self._open_hold = 0
        self._active_subgoal = ""
        self._clear_goal: np.ndarray | None = None
        self._handle_grasped = False

    def reset(self):
        self._close_hold = 0
        self._release_hold = 0
        self._open_hold = 0
        self._active_subgoal = ""
        self._clear_goal = None
        self._handle_grasped = False

    def _pd(self, target_xyz: np.ndarray, tcp_xyz: np.ndarray, grip: float) -> np.ndarray:
        err = target_xyz - tcp_xyz
        dist = float(np.linalg.norm(err))
        step = min(dist * self.gain, self.max_step) * (err / dist) if dist > 1e-6 else np.zeros(3)
        return np.array([step[0], step[1], step[2], grip], dtype=np.float32)

    def act(self, env, subgoal: str) -> np.ndarray:
        u = env.unwrapped
        tcp = u.agent.tcp.pose.p[0].cpu().numpy()
        finger_q = float(u.agent.robot.get_qpos()[0, -2:].mean().item())
        held = u.grasped_color()

        # Finish stationary finger-open release before lifting so fingers never drag the cube.
        if self._release_hold > 0:
            self._release_hold -= 1
            return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

        # Always finish upward release retraction before starting next subgoal.
        if self._open_hold > 0:
            self._open_hold -= 1
            return self._pd(tcp + np.array([0.0, 0.0, 0.06]), tcp, 1.0)

        if subgoal != self._active_subgoal:
            self._active_subgoal = subgoal
            self._close_hold = 0
            self._clear_goal = None
            self._handle_grasped = False

        parts = subgoal.split()
        if parts[0] == "pick":
            return self._act_pick(u, tcp, finger_q, held, parts[1])
        if parts[0] == "stack":
            src, dst = parts[1], parts[3]
            dst_p = u.cubes[dst].pose.p[0].cpu().numpy()
            goal = np.array([dst_p[0], dst_p[1], dst_p[2] + 2.0 * u.half_size_val + 0.001])
            return self._act_place(u, tcp, finger_q, held, src, goal, tol=0.008)
        if parts[0] == "clear":
            src = parts[1]
            if self._clear_goal is None:
                self._clear_goal = u.clear_target_pos(src)
            return self._act_place(u, tcp, finger_q, held, src, self._clear_goal, tol=0.015)
        if parts[0] == "put" and len(parts) == 5 and parts[4] == "bin":
            src, bin_c = parts[1], parts[3]
            bx, by = u.BIN_POS[bin_c]
            goal = np.array([bx, by, u.half_size_val + 0.004])
            return self._act_place(u, tcp, finger_q, held, src, goal, tol=0.008)
        if parts[0] == "put" and len(parts) == 5 and parts[4] == "drawer":
            src, drawer = parts[1], parts[3]
            if not u.is_drawer_open(drawer):
                return self._act_open_drawer(u, tcp, finger_q, held, drawer)
            goal = u.drawer_drop_pos(drawer)
            return self._act_place(u, tcp, finger_q, held, src, goal, tol=0.014)
        if parts[0] == "open" and len(parts) == 3 and parts[2] == "drawer":
            return self._act_open_drawer(u, tcp, finger_q, held, parts[1])
        if parts[0] == "close" and len(parts) == 3 and parts[2] == "drawer":
            return self._act_close_drawer(u, tcp, finger_q, held, parts[1])
        raise ValueError(f"Unrecognized subgoal: {subgoal!r}")

    def _act_pick(
        self,
        u,
        tcp: np.ndarray,
        finger_q: float,
        held: str | None,
        color: str,
    ) -> np.ndarray:
        if held is not None and held != color:
            self._open_hold = 6
            return self._pd(tcp + np.array([0.0, 0.0, 0.06]), tcp, 1.0)

        cube_p = u.cubes[color].pose.p[0].cpu().numpy()
        clear_z = max(0.16, float(cube_p[2]) + 0.09)

        if held == color:
            self._close_hold = 0
            return self._pd(np.array([cube_p[0], cube_p[1], clear_z]), tcp, -1.0)

        if self._close_hold > 0:
            self._close_hold -= 1
            if self._close_hold == 0 and held != color:
                self._open_hold = 6
                return self._pd(cube_p + np.array([0.0, 0.0, 0.06]), tcp, 1.0)
            return self._pd(cube_p, tcp, -1.0)

        xy_err = float(np.linalg.norm(tcp[:2] - cube_p[:2]))
        if xy_err > 0.012:
            if xy_err > 0.035:
                if tcp[2] < clear_z - 0.02:
                    return self._pd(np.array([tcp[0], tcp[1], clear_z]), tcp, 1.0)
                return self._pd(np.array([cube_p[0], cube_p[1], clear_z]), tcp, 1.0)
            local_z = float(cube_p[2]) + 0.050
            if tcp[2] < local_z - 0.015:
                return self._pd(np.array([tcp[0], tcp[1], local_z]), tcp, 1.0)
            return self._pd(np.array([cube_p[0], cube_p[1], max(float(tcp[2]), local_z)]), tcp, 1.0)

        z_err = abs(float(tcp[2] - cube_p[2]))
        if z_err > 0.006:
            return self._pd(cube_p, tcp, 1.0)

        self._close_hold = 8
        return self._pd(cube_p, tcp, -1.0)

    def _act_place(
        self,
        u,
        tcp: np.ndarray,
        finger_q: float,
        held: str | None,
        src_color: str,
        goal_xyz: np.ndarray,
        tol: float,
    ) -> np.ndarray:
        src_p = u.cubes[src_color].pose.p[0].cpu().numpy()
        err = goal_xyz - src_p
        xy_to_goal = float(np.linalg.norm(err[:2]))
        z_to_goal = abs(float(err[2]))

        if held != src_color:
            if xy_to_goal <= tol * 2.0 and z_to_goal <= 0.014:
                return self._pd(tcp + np.array([0.0, 0.0, 0.07]), tcp, 1.0)
            return self._act_pick(u, tcp, finger_q, held, src_color)

        # Compensate for grasp offset (tcp - src_p) so the cube center hits goal_xyz.
        grasp_offset = tcp - src_p
        goal_tcp = goal_xyz + grasp_offset
        transit_z = max(0.17, float(goal_tcp[2]) + 0.075)

        if xy_to_goal > tol:
            if xy_to_goal > 0.035:
                if tcp[2] < transit_z - 0.025:
                    return self._pd(np.array([tcp[0], tcp[1], transit_z]), tcp, -1.0)
                return self._pd(np.array([goal_tcp[0], goal_tcp[1], transit_z]), tcp, -1.0)
            local_z = float(goal_tcp[2]) + 0.030
            if tcp[2] < local_z - 0.010:
                return self._pd(np.array([tcp[0], tcp[1], local_z]), tcp, -1.0)
            return self._pd(np.array([goal_tcp[0], goal_tcp[1], max(float(tcp[2]), local_z)]), tcp, -1.0)

        if src_p[2] > goal_xyz[2] + 0.004:
            return self._pd(goal_tcp, tcp, -1.0)

        # Open fingers in place for 3 steps before lifting to avoid dragging the placed cube.
        self._release_hold = 2
        self._open_hold = 5
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    def _act_open_drawer(
        self,
        u,
        tcp: np.ndarray,
        finger_q: float,
        held: str | None,
        drawer: str,
    ) -> np.ndarray:
        if held is not None:
            self._open_hold = 6
            return self._pd(tcp + np.array([0.0, 0.0, 0.06]), tcp, 1.0)

        handle_p = u.drawer_handle_pos(drawer)
        clear_z = 0.165
        if u.is_drawer_open(drawer):
            self._handle_grasped = False
            self._open_hold = 5
            return self._pd(tcp + np.array([0.0, 0.0, 0.06]), tcp, 1.0)

        xy_err = float(np.linalg.norm(tcp[:2] - handle_p[:2]))
        z_err = abs(float(tcp[2] - handle_p[2]))

        # Pull straight back along -X while firmly gripping the knob handle.
        if self._handle_grasped:
            if xy_err > 0.032 or z_err > 0.028 or finger_q < 0.006:
                self._handle_grasped = False
                self._open_hold = 5
                return self._pd(tcp + np.array([0.0, 0.0, 0.06]), tcp, 1.0)
            target_x = u.drawer_closed_handle_x() - 0.125
            pull_target = np.array([target_x, handle_p[1], handle_p[2]], dtype=np.float32)
            return self._pd(pull_target, tcp, -1.0)

        if self._close_hold > 0:
            self._close_hold -= 1
            if self._close_hold == 0:
                if finger_q >= 0.006 and xy_err <= 0.026:
                    self._handle_grasped = True
                else:
                    self._open_hold = 5
                    return self._pd(tcp + np.array([0.0, 0.0, 0.06]), tcp, 1.0)
            return self._pd(handle_p, tcp, -1.0)

        if xy_err > 0.012:
            if tcp[2] < clear_z - 0.02:
                return self._pd(np.array([tcp[0], tcp[1], clear_z]), tcp, 1.0)
            return self._pd(np.array([handle_p[0], handle_p[1], clear_z]), tcp, 1.0)

        if z_err > 0.008:
            return self._pd(handle_p, tcp, 1.0)

        self._close_hold = 8
        return self._pd(handle_p, tcp, -1.0)

    def _act_close_drawer(
        self,
        u,
        tcp: np.ndarray,
        finger_q: float,
        held: str | None,
        drawer: str,
    ) -> np.ndarray:
        del finger_q
        if held is not None:
            self._open_hold = 6
            return self._pd(tcp + np.array([0.0, 0.0, 0.06]), tcp, 1.0)

        handle_p = u.drawer_handle_pos(drawer)
        clear_z = 0.165
        if u.is_drawer_closed(drawer):
            self._open_hold = 4
            return self._pd(tcp + np.array([-0.03, 0.0, 0.06]), tcp, 1.0)

        # Bumper-push closed: position closed fingers just in front of knob (-X), then push +X.
        push_z = float(handle_p[2])
        approach_x = float(handle_p[0]) - 0.038
        aligned_y = abs(float(tcp[1] - handle_p[1])) <= 0.018
        in_front = float(tcp[0]) <= float(handle_p[0]) - 0.014
        at_push_z = abs(float(tcp[2]) - push_z) <= 0.014

        if aligned_y and in_front and at_push_z:
            goal_x = u.drawer_closed_handle_x() - 0.016
            return self._pd(np.array([goal_x, handle_p[1], push_z]), tcp, -1.0)

        if not (aligned_y and in_front):
            if tcp[2] < clear_z - 0.02:
                return self._pd(np.array([tcp[0], tcp[1], clear_z]), tcp, -1.0)
            return self._pd(np.array([approach_x, handle_p[1], clear_z]), tcp, -1.0)

        return self._pd(np.array([approach_x, handle_p[1], push_z]), tcp, -1.0)
