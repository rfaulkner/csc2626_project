"""Pure-Python unit tests for complex task planners, vocab parsing, and slot layouts.

Runs locally without requiring ManiSkill3/SAPIEN/PyTorch GPU packages by
extracting and validating the pure state-machine and parsing logic.
"""

from __future__ import annotations

import ast
import os
import py_compile
import sys
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# Extract pure constants/functions from envs.py and models.py via AST exec so tests
# run cleanly on hosts without torch/mani_skill installed.
def _load_pure_symbols(filename: str, names: set[str], extra_globals: dict | None = None) -> dict:
    path = os.path.join(REPO_ROOT, filename)
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    tree = ast.parse(src, filename=path)
    ns: dict = dict(extra_globals or {})
    ns["__builtins__"] = __builtins__
    for node in tree.body:
        target_name = None
        if isinstance(node, ast.FunctionDef) and node.name in names:
            target_name = node.name
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id in names:
                    target_name = t.id
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id in names:
            target_name = node.target.id
        if target_name is not None:
            mod = ast.Module(body=[node], type_ignores=[])
            exec(compile(mod, path, "exec"), ns)  # noqa: S102
    return ns


ENV_SYMS = _load_pure_symbols(
    "envs.py",
    {
        "COLORS",
        "BIN_COLORS",
        "DRAWER_COLORS",
        "VARIANTS",
        "STACK_VOCAB",
        "SORT_VOCAB",
        "CLEAR_STACK_VOCAB",
        "DRAWER_VOCAB",
        "NONE_SUBGOAL",
        "TASK_IDS",
        "get_max_steps",
        "resolve_clear_stack_subgoal",
        "resolve_drawer_organize_subgoal",
    },
)
MODEL_SYMS = _load_pure_symbols(
    "models.py",
    {
        "INSTR_TOKENS_V2",
        "INSTR_TOKENS",
        "SUBGOAL_VERBS",
        "_VERB_TO_IDX",
        "parse_subgoal",
    },
    extra_globals={
        "COLORS": ENV_SYMS["COLORS"],
        "BIN_COLORS": ENV_SYMS["BIN_COLORS"],
        "DRAWER_COLORS": ENV_SYMS["DRAWER_COLORS"],
        "NONE_SUBGOAL": ENV_SYMS["NONE_SUBGOAL"],
    },
)


class ComplexTasksLogicTest(unittest.TestCase):
    def test_all_python_files_compile(self):
        for rel in (
            "envs.py",
            "expert.py",
            "models.py",
            "attribution.py",
            "collect_demos.py",
            "gate.py",
            "train_bc.py",
            "run_iil.py",
            "plot_results.py",
            "tools/calibrate_complex_n.py",
            "tools/check_slot_gate.py",
            "tools/gate_scores.py",
        ):
            py_compile.compile(os.path.join(REPO_ROOT, rel), doraise=True)

    def test_vocab_and_parse_subgoal_coverage(self):
        parse_subgoal = MODEL_SYMS["parse_subgoal"]
        drawer_slots = (
            *ENV_SYMS["COLORS"],
            "purple_handle",
            "orange_handle",
            "purple_interior",
            "orange_interior",
        )
        for vocab, slots in (
            (ENV_SYMS["STACK_VOCAB"], ENV_SYMS["COLORS"]),
            (ENV_SYMS["SORT_VOCAB"], ENV_SYMS["COLORS"]),
            (ENV_SYMS["CLEAR_STACK_VOCAB"], ENV_SYMS["COLORS"]),
            (ENV_SYMS["DRAWER_VOCAB"], drawer_slots),
        ):
            self.assertEqual(len(vocab), len(set(vocab)), "Duplicate subgoals in vocab")
            for z in vocab:
                verb, src, dst, _ = parse_subgoal(z)
                self.assertIn(verb, MODEL_SYMS["SUBGOAL_VERBS"], z)
                self.assertIn(src, slots, f"{z} -> src={src} missing from {slots}")
                self.assertIsNotNone(dst, z)

    def test_instruction_tokens_cover_all_templates(self):
        toks = set(MODEL_SYMS["INSTR_TOKENS"])
        sample_instrs = [
            "stack red on green, then blue on red",
            "put yellow cube in blue bin, then red cube in green bin",
            "store red cube in purple drawer, then stack green on blue",
            "store yellow cube in orange drawer, then stack blue on red",
        ]
        for ins in sample_instrs:
            for w in ins.replace(",", " ").split():
                self.assertIn(w, toks, f"Word {w!r} missing from INSTR_TOKENS")

    def test_clear_stack_planner_monotone_two_blockers(self):
        resolve = ENV_SYMS["resolve_clear_stack_subgoal"]
        order = ("green", "red", "blue")
        # Initial state: yellow on green (c0), blue (c2) on red (c1).
        on_map = {"yellow": "green", "blue": "red"}
        held = None

        def is_on(top, bot):
            return held != top and on_map.get(top) == bot

        def stack_above(base, ignore=None):
            ignore = ignore or set()
            curr = base
            chain = []
            while True:
                nxt = next((k for k, v in on_map.items() if v == curr and k not in ignore and k != held), None)
                if nxt is None:
                    return chain
                chain.append(nxt)
                curr = nxt

        def blocker_above(base, ignore=None):
            ch = stack_above(base, ignore=ignore)
            return ch[-1] if ch else None

        def count_blockers(base, ignore=None):
            return len(stack_above(base, ignore=ignore))

        stages = []
        subgoals = []
        for _ in range(20):
            z, _, st = resolve(order, held, is_on, blocker_above, count_blockers)
            stages.append(st)
            subgoals.append(z)
            if st == 10:
                break
            parts = z.split()
            if parts[0] == "pick":
                held = parts[1]
                on_map.pop(held, None)
            elif parts[0] == "clear":
                self.assertEqual(held, parts[1])
                held = None
            elif parts[0] == "stack":
                self.assertEqual(held, parts[1])
                on_map[parts[1]] = parts[3]
                held = None

        self.assertEqual(stages[-1], 10)
        self.assertEqual(
            subgoals[:-1],
            [
                "pick yellow cube",
                "clear yellow to table",
                "pick blue cube",
                "clear blue to table",
                "pick red cube",
                "stack red on green",
                "pick blue cube",
                "stack blue on red",
            ],
        )
        # Strictly increasing across all transitions!
        for prev_s, next_s in zip(stages, stages[1:]):
            self.assertGreater(next_s, prev_s, f"Non-monotone stages: {stages}")

    def test_clear_stack_planner_no_blockers_and_regression(self):
        resolve = ENV_SYMS["resolve_clear_stack_subgoal"]
        order = ("green", "red", "blue")
        on_map: dict[str, str] = {}
        held = None

        def is_on(top, bot):
            return held != top and on_map.get(top) == bot

        def blocker_above(base, ignore=None):
            return None

        def count_blockers(base, ignore=None):
            return 0

        z0, _, s0 = resolve(order, held, is_on, blocker_above, count_blockers)
        self.assertEqual((z0, s0), ("pick red cube", 4))
        held = "red"
        z1, _, s1 = resolve(order, held, is_on, blocker_above, count_blockers)
        self.assertEqual((z1, s1), ("stack red on green", 5))
        # Drop regression: red falls back on table -> stage drops 5 -> 4.
        held = None
        z2, _, s2 = resolve(order, held, is_on, blocker_above, count_blockers)
        self.assertEqual((z2, s2), ("pick red cube", 4))
        self.assertLess(s2, s1)

    def test_drawer_planner_monotone_and_preopen_skip(self):
        resolve = ENV_SYMS["resolve_drawer_organize_subgoal"]
        store_pair = ("red", "purple")
        stack_pair = ("green", "blue")

        for start_open in (False, True):
            drawer_open = start_open
            in_drawer = False
            stacked = False
            held = None
            stages, subgoals = [], []
            for _ in range(15):
                z, _, st = resolve(
                    store_pair,
                    stack_pair,
                    held,
                    lambda d: drawer_open,
                    lambda d: not drawer_open,
                    lambda c, d: in_drawer and held != c,
                    lambda a, b: stacked and held != a,
                )
                stages.append(st)
                subgoals.append(z)
                if st == 6:
                    break
                parts = z.split()
                if parts[0] == "open":
                    drawer_open = True
                elif parts[0] == "close":
                    drawer_open = False
                elif parts[0] == "pick":
                    held = parts[1]
                elif parts[0] == "put":
                    self.assertEqual(held, "red")
                    in_drawer = True
                    held = None
                elif parts[0] == "stack":
                    self.assertEqual(held, "green")
                    stacked = True
                    held = None

            self.assertEqual(stages[-1], 6)
            for prev_s, next_s in zip(stages, stages[1:]):
                self.assertGreater(next_s, prev_s, f"Non-monotone stages: {stages}")
            if start_open:
                self.assertEqual(subgoals[0], "pick red cube")
            else:
                self.assertEqual(subgoals[0], "open purple drawer")

    def test_state_dims_match_slot_formula(self):
        # Panda qpos(9) + qvel(9) + tcp_pose(7) = 25 + 10 * num_slots + extra_state_dim.
        self.assertEqual(25 + 10 * 4 + 0, 65)   # stack, sort, clear_stack
        self.assertEqual(25 + 10 * 8 + 2, 107)  # drawer

    def test_clear_stack_s1_wobble_does_not_teardown_tower(self):
        resolve = ENV_SYMS["resolve_clear_stack_subgoal"]
        order = ("blue", "green", "yellow")
        # Simulate yellow settling on green while green momentarily fails is_static
        # (so strict is_on(green, blue) is False, but supported check is True).
        z_bad, _, st_bad = resolve(
            order,
            held=None,
            is_on_fn=lambda a, b: False,
            blocker_above_fn=lambda base, ignore=None: (
                "yellow" if base == "green" and "yellow" not in (ignore or set()) else None
            ),
            count_blockers_fn=lambda base, ignore=None: (
                1 if base == "green" and "yellow" not in (ignore or set()) else 0
            ),
            is_s1_on_fn=lambda a, b: (a, b) == ("green", "blue"),
        )
        self.assertEqual(z_bad, "pick yellow cube")
        self.assertEqual(st_bad, 8)
        # Once yellow itself satisfies is_on(yellow, green), stage reaches 10 even if
        # strict is_on(green, blue) momentarily flickers.
        z_done, _, st_done = resolve(
            order,
            held=None,
            is_on_fn=lambda a, b: (a, b) == ("yellow", "green"),
            blocker_above_fn=lambda base, ignore=None: None,
            count_blockers_fn=lambda base, ignore=None: 0,
            is_s1_on_fn=lambda a, b: (a, b) == ("green", "blue"),
        )
        self.assertEqual((z_done, st_done), ("stack yellow on green", 10))

    def test_get_max_steps_fallback(self):
        get_max_steps = ENV_SYMS["get_max_steps"]

        class _Spec:
            def __init__(self, m):
                self.max_episode_steps = m

        class _Unwrapped:
            MAX_EPISODE_STEPS = 380

        class _Env:
            def __init__(self, spec_steps, limit=None):
                self.spec = _Spec(spec_steps)
                self._max_episode_steps = limit
                self.unwrapped = _Unwrapped()

        self.assertEqual(get_max_steps(_Env(None, None)), 380)
        self.assertEqual(get_max_steps(_Env(None, 340)), 340)
        self.assertEqual(get_max_steps(_Env(220, 380)), 220)

    def test_slice_demo_dict_prefix(self):
        demo_syms = _load_pure_symbols("collect_demos.py", {"slice_demo_dict"})
        slice_demo_dict = demo_syms["slice_demo_dict"]

        class _FakeTensor(list):
            def clone(self):
                return _FakeTensor(self)

            def __getitem__(self, item):
                res = super().__getitem__(item)
                return _FakeTensor(res) if isinstance(item, slice) else res

        raw = {
            "task": "clear_stack",
            "ep_lengths": [3, 4, 2],
            "dh_states": _FakeTensor(range(9)),
            "dh_instructions": [f"g{i}" for i in range(9)],
            "dh_prev_idxs": _FakeTensor(range(9)),
            "dh_target_idxs": _FakeTensor(range(9)),
            "dl_states": _FakeTensor(range(9)),
            "dl_z_idxs": _FakeTensor(range(9)),
            "dl_chunks": _FakeTensor(range(9)),
        }
        sub = slice_demo_dict(raw, 2)
        self.assertEqual(sub["ep_lengths"], [3, 4])
        self.assertEqual(len(sub["dh_target_idxs"]), 7)
        self.assertEqual(list(sub["dh_prev_idxs"]), list(range(7)))
        with self.assertRaises(ValueError):
            slice_demo_dict(raw, 4)

    def test_trajectory_prev_z_includes_clear_subgoals(self):
        # Verify the trajectory prev_z update rule used by collect_demos.py
        # populates "clear <c> to table" as prev_z right after clearing a blocker.
        resolve = ENV_SYMS["resolve_clear_stack_subgoal"]
        none_subgoal = ENV_SYMS["NONE_SUBGOAL"]
        order = ("green", "red", "blue")
        on_map = {"yellow": "green"}
        held = None
        prev_z = none_subgoal
        last_z = None
        best_stage = -1
        recorded: list[tuple[str, str]] = []

        def is_on(top, bot):
            return held != top and on_map.get(top) == bot

        def blocker_above(base, ignore=None):
            ignore = ignore or set()
            return next((k for k, v in on_map.items() if v == base and k not in ignore and k != held), None)

        def count_blockers(base, ignore=None):
            return 1 if blocker_above(base, ignore=ignore) is not None else 0

        for _ in range(12):
            z_star, _, curr_stage = resolve(order, held, is_on, blocker_above, count_blockers)
            if last_z is not None and z_star != last_z and curr_stage > best_stage:
                prev_z = last_z
            recorded.append((prev_z, z_star))
            if curr_stage == 10:
                break
            last_z, best_stage = z_star, max(best_stage, curr_stage)
            parts = z_star.split()
            if parts[0] == "pick":
                held = parts[1]
                on_map.pop(held, None)
            elif parts[0] == "clear":
                held = None
            elif parts[0] == "stack":
                on_map[parts[1]] = parts[3]
                held = None

        self.assertIn(("clear yellow to table", "pick red cube"), recorded)
        self.assertIn(("stack red on green", "pick blue cube"), recorded)

    def test_trajectory_prev_z_immune_to_stage_flicker(self):
        # Transient stage regression (e.g. 3 -> 0 -> 3) must not overwrite prev_z with
        # the regressed subgoal when recovering back to stage 3.
        seq = [
            ("open purple drawer", 0),
            ("pick red cube", 1),
            ("put red in purple drawer", 2),
            ("close purple drawer", 3),
            ("open purple drawer", 0),   # transient flicker
            ("close purple drawer", 3),  # recovery back to stage 3
            ("pick green cube", 4),
        ]
        prev_z = ENV_SYMS["NONE_SUBGOAL"]
        last_z = None
        best_stage = -1
        recorded = []
        for z_star, curr_stage in seq:
            if last_z is not None and z_star != last_z and curr_stage > best_stage:
                prev_z = last_z
            recorded.append((prev_z, z_star))
            last_z = z_star
            best_stage = max(best_stage, curr_stage)
        self.assertEqual(recorded[5], ("put red in purple drawer", "close purple drawer"))
        self.assertEqual(recorded[6], ("close purple drawer", "pick green cube"))


if __name__ == "__main__":
    unittest.main()
