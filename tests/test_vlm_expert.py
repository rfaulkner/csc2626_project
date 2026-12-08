"""Pure-Python unit tests for VLM supervisor prompting, parsing, server, and plotting.

Runs locally without GPU/torch/ManiSkill3 using numpy + Pillow + stdlib HTTP.
"""

from __future__ import annotations

from http.server import ThreadingHTTPServer
import os
import py_compile
import sys
import tempfile
import threading
import unittest

import numpy as np
from PIL import Image

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from vlm_expert import (  # noqa: E402
    HTTPVLMBackend,
    OpenAICompatVLMBackend,
    VLMOracle,
    build_vlm_prompt,
    compose_views_image,
    parse_vlm_choice,
    select_candidates,
)
from tools.vlm_server import make_handler  # noqa: E402


STACK_VOCAB = [f"pick {c} cube" for c in ("red", "green", "blue", "yellow")] + [
    f"stack {a} on {b}"
    for a in ("red", "green", "blue", "yellow")
    for b in ("red", "green", "blue", "yellow")
    if a != b
]


class _MockBackend:
    def __init__(self, responses: list[str]):
        self.responses = list(responses)
        self.calls = 0

    def predict(self, images, prompt, candidates):
        raw = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        subgoal, ok = parse_vlm_choice(raw, candidates)
        return {
            "subgoal": subgoal or candidates[0],
            "raw_text": raw,
            "parse_ok": ok,
            "latency_s": 0.01,
        }


class _MockEnv:
    def __init__(self, instruction: str, vocab: list[str], z_true: str, held: str | None = None):
        self.instruction = instruction
        self.vocab = vocab
        self._z_true = z_true
        self._held = held

    @property
    def unwrapped(self):
        return self

    def oracle_subgoal(self):
        return self._z_true, "<none>"

    def grasped_color(self):
        return self._held

    def render_views(self, views=("front_view", "top_view")):
        out = {}
        for i, v in enumerate(views):
            arr = np.zeros((64, 64, 3), dtype=np.uint8)
            arr[:, :, i % 3] = 200
            out[v] = arr
        return out


class VLMExpertTest(unittest.TestCase):
    def test_all_vlm_files_compile(self):
        for rel in (
            "envs.py",
            "vlm_expert.py",
            "run_iil.py",
            "plot_results.py",
            "tools/vlm_server.py",
            "tools/eval_vlm_oracle.py",
        ):
            py_compile.compile(os.path.join(REPO_ROOT, rel), doraise=True)

    def test_compose_views_stitched_and_separate(self):
        views = {
            "front_view": np.full((64, 64, 3), 120, dtype=np.uint8),
            "top_view": np.full((64, 64, 3), 200, dtype=np.uint8),
        }
        stitched = compose_views_image(views, ("front_view", "top_view"), layout="stitched")
        self.assertEqual(len(stitched), 1)
        self.assertIsInstance(stitched[0], Image.Image)
        self.assertEqual(stitched[0].size, (64 * 2 + 4, 64 + 26))

        sep = compose_views_image(views, ("front_view", "top_view"), layout="separate")
        self.assertEqual(len(sep), 2)
        self.assertEqual(sep[0].size, (64, 64))

    def test_select_candidates_full_vs_relevant(self):
        ins = "stack red on green, then blue on red"
        full = select_candidates(STACK_VOCAB, ins, scope="full")
        self.assertEqual(len(full), 16)

        rel = select_candidates(STACK_VOCAB, ins, scope="relevant")
        self.assertTrue(all("yellow" not in z for z in rel))
        self.assertIn("pick red cube", rel)
        self.assertIn("stack red on green", rel)
        self.assertIn("stack blue on red", rel)

    def test_parse_vlm_choice_formats(self):
        cands = ["pick red cube", "pick green cube", "stack red on green", "stack blue on red"]
        cases = [
            ("Held: none\nStep1Done: no\nNextSubgoal: pick red cube\nChoice: A", "pick red cube", True),
            ("Held: red\nStep1Done: no\nNextSubgoal: stack red on green\n**Choice:** [C]", "stack red on green", True),
            ("Held: none\nStep1Done: no\nNextSubgoal: pick green cube\nChoice: Z", "pick green cube", True),
            ("The robot should execute stack blue on red now.", "stack blue on red", True),
            ("B.", "pick green cube", True),
            ("Choice: Z", None, False),
            ("completely unrelated gibberish", None, False),
        ]
        for raw, expected, ok in cases:
            got, parsed = parse_vlm_choice(raw, cands)
            self.assertEqual((got, parsed), (expected, ok), f"Failed on {raw!r}")

    def test_prompt_contains_all_candidates(self):
        prompt = build_vlm_prompt(
            "stack red on green, then blue on red",
            STACK_VOCAB,
            num_views=2,
            cot=True,
        )
        self.assertIn("A. pick red cube", prompt)
        self.assertIn("P. stack yellow on blue", prompt)
        self.assertIn("Choice: <single letter A-P>", prompt)

    def test_vlm_oracle_and_http_server_roundtrip(self):
        backend = _MockBackend(
            [
                "Held: none\nProgress: step 1 no\nChoice: A",
                "Held: red\nProgress: step 1 no\nChoice: C",
            ]
        )
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(backend, threading.Lock()))
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                oracle = VLMOracle(
                    vocab=STACK_VOCAB,
                    server_url=f"http://127.0.0.1:{port}",
                    save_image_dir=tmp,
                    save_max_images=5,
                )
                env1 = _MockEnv(
                    "stack red on green, then blue on red",
                    STACK_VOCAB,
                    z_true="pick red cube",
                )
                z1 = oracle.query(env1, z_learner="pick blue cube")
                self.assertEqual(z1, "pick red cube")
                self.assertEqual(oracle.stats.correct_queries, 1)

                env2 = _MockEnv(
                    "stack red on green, then blue on red",
                    STACK_VOCAB,
                    z_true="stack red on green",
                )
                z2 = oracle.query(env2, z_learner="pick red cube")
                self.assertEqual(z2, "pick blue cube")  # C = index 2 -> pick blue cube (mismatch!)
                self.assertEqual(oracle.stats.total_queries, 2)
                self.assertEqual(oracle.stats.correct_queries, 1)
                self.assertEqual(oracle.stats.saved_images, 2)
                saved = sorted(os.listdir(tmp))
                self.assertEqual(saved, ["q0001_ok.png", "q0002_err.png"])
        finally:
            server.shutdown()
            server.server_close()

    def test_drawer_28_vocab_numeric_ids_and_rules(self):
        colors = ("red", "green", "blue", "yellow")
        drawers = ("purple", "orange")
        drawer_vocab = (
            [f"open {d} drawer" for d in drawers]
            + [f"close {d} drawer" for d in drawers]
            + [f"pick {c} cube" for c in colors]
            + [f"put {c} in {d} drawer" for c in colors for d in drawers]
            + [f"stack {a} on {b}" for a in colors for b in colors if a != b]
        )
        self.assertEqual(len(drawer_vocab), 28)
        prompt = build_vlm_prompt(
            "store red cube in purple drawer, then stack green on blue",
            drawer_vocab,
            num_views=2,
            cot=True,
        )
        self.assertIn("1. open purple drawer", prompt)
        self.assertIn("28. stack yellow on blue", prompt)
        self.assertIn("Choice: <single integer 1-28>", prompt)
        self.assertIn("open <color> drawer", prompt)

        self.assertEqual(
            parse_vlm_choice("Held: none\nProgress: no\nChoice: 1", drawer_vocab),
            ("open purple drawer", True),
        )
        self.assertEqual(
            parse_vlm_choice("Held: yellow\nProgress: step 1 yes\n**Choice:** [28]", drawer_vocab),
            ("stack yellow on blue", True),
        )
        self.assertEqual(parse_vlm_choice("14.", drawer_vocab), (drawer_vocab[13], True))
        self.assertEqual(parse_vlm_choice("Choice: 29", drawer_vocab), (None, False))

    def test_clear_stack_relevant_candidates_preserve_blocker_picks(self):
        clear_vocab = STACK_VOCAB + [f"clear {c} to table" for c in ("red", "green", "blue", "yellow")]
        rel = select_candidates(clear_vocab, "stack red on green, then blue on red", scope="relevant")
        self.assertIn("pick yellow cube", rel)
        self.assertIn("clear yellow to table", rel)
        prompt = build_vlm_prompt("stack red on green, then blue on red", rel, cot=True)
        self.assertIn("Blocker rule", prompt)

    def test_openai_compat_backend_payload_and_url(self):
        be = OpenAICompatVLMBackend(
            model_id="gemini-2.5-flash",
            api_base="https://example.invalid/v1",
            api_key="test-key",
        )
        self.assertEqual(be.url, "https://example.invalid/v1/chat/completions")
        img = Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8))
        payload = be.build_payload([img], "hello")
        self.assertEqual(payload["model"], "gemini-2.5-flash")
        content = payload["messages"][0]["content"]
        self.assertEqual(content[0]["type"], "image_url")
        self.assertTrue(content[0]["image_url"]["url"].startswith("data:image/png;base64,"))
        self.assertEqual(content[1], {"type": "text", "text": "hello"})

    def test_gripper_hint_modes_and_tags(self):
        ins = "stack red on green, then blue on red"
        p_none = build_vlm_prompt(ins, STACK_VOCAB, gripper_hint="none", held_color="red")
        self.assertNotIn("Robot proprioception", p_none)
        self.assertNotIn("Robot gripper state", p_none)

        p_bin_held = build_vlm_prompt(ins, STACK_VOCAB, gripper_hint="binary", held_color="red")
        self.assertIn("CLOSED and currently holding a cube", p_bin_held)
        self.assertNotIn("holding the red cube", p_bin_held)

        p_bin_empty = build_vlm_prompt(ins, STACK_VOCAB, gripper_hint="binary", held_color=None)
        self.assertIn("OPEN and EMPTY", p_bin_empty)

        p_col_held = build_vlm_prompt(ins, STACK_VOCAB, gripper_hint="color", held_color="red")
        self.assertIn("holding the red cube", p_col_held)
        self.assertIn("Held MUST be `red`", p_col_held)

        p_col_empty = build_vlm_prompt(ins, STACK_VOCAB, gripper_hint="color", held_color=None)
        self.assertIn("EMPTY (not holding any cube)", p_col_empty)

        be = _MockBackend(["Held: red\nStep1Done: no\nNextSubgoal: stack red on green\nChoice: E"])
        o_none = VLMOracle(STACK_VOCAB, backend=be, gripper_hint="none")
        o_bin = VLMOracle(STACK_VOCAB, backend=be, gripper_hint="binary")
        o_col = VLMOracle(STACK_VOCAB, backend=be, gripper_hint="color")
        self.assertEqual(o_none.tag, "vlm:Qwen2.5-VL-7B-Instruct")
        self.assertEqual(o_bin.tag, "vlm_grip:Qwen2.5-VL-7B-Instruct")
        self.assertEqual(o_col.tag, "vlm_held:Qwen2.5-VL-7B-Instruct")

        env = _MockEnv(ins, STACK_VOCAB, z_true="stack red on green", held="red")
        self.assertEqual(o_col.query(env), "stack red on green")

        import plot_results

        self.assertEqual(
            plot_results.channel_key({"channel": "route", "supervisor": o_bin.tag, "oracle_noise": "0"}),
            "route@vlm_grip",
        )
        self.assertEqual(
            plot_results.channel_key({"channel": "lang", "supervisor": o_col.tag, "oracle_noise": "0"}),
            "lang@vlm_held",
        )
        self.assertTrue(plot_results.is_vlm_channel("route@vlm_grip"))
        self.assertTrue(plot_results.is_vlm_channel("lang@vlm_held"))


if __name__ == "__main__":
    unittest.main()
