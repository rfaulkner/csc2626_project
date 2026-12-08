"""Vision-Language Model (VLM) language supervisor for robot-gated IIL.

Drop-in replacement for `expert.LanguageOracle` that predicts the next subgoal
z* solely from rendered RGB camera views, the task instruction g, and the valid
subgoal vocabulary Z (no privileged simulator state).

Supports:
  - Local offline HuggingFace VLMs (e.g. Qwen/Qwen2.5-VL-7B-Instruct or 3B)
    without requiring `qwen_vl_utils` or `accelerate`.
  - Shared local HTTP VLM server (`tools/vlm_server.py`) so parallel Slurm
    workers on one GPU slice share a single loaded model.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import io
import json
import os
import re
import string
import time
from typing import Any
import urllib.request

import numpy as np
from PIL import Image, ImageDraw

DEFAULT_VLM_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
GRIPPER_HINT_MODES: tuple[str, ...] = ("none", "binary", "color")
VIEW_TITLES: dict[str, str] = {
    "front_view": "FRONT 3/4 VIEW (height & grasp)",
    "top_view": "TOP-DOWN VIEW (layout & bins)",
}
OPTION_LETTERS = tuple(string.ascii_uppercase)


def compose_views_image(
    views: dict[str, np.ndarray],
    view_order: tuple[str, ...] | None = None,
    layout: str = "stitched",
    header_px: int = 26,
) -> list[Image.Image]:
    """Convert rendered RGB arrays into PIL image(s) for VLM input.

    - layout='stitched': combines multiple views side-by-side with clean header
      labels into a single RGB image (works universally across HF VLMs).
    - layout='separate': returns one PIL image per view in `view_order`.
    """
    names = tuple(view_order) if view_order is not None else tuple(views.keys())
    pil_views: list[tuple[str, Image.Image]] = []
    for name in names:
        if name not in views:
            raise KeyError(f"Missing view {name!r}; available={list(views.keys())}")
        arr = np.asarray(views[name])
        if arr.dtype != np.uint8:
            arr = np.clip(arr * 255.0 if arr.max() <= 1.0 else arr, 0, 255).astype(
                np.uint8
            )
        pil_views.append((name, Image.fromarray(arr[..., :3], mode="RGB")))

    if not pil_views:
        raise ValueError("No camera views provided.")
    if layout == "separate" or len(pil_views) == 1:
        return [img for _, img in pil_views]

    gap = 4
    max_h = max(img.height for _, img in pil_views)
    total_w = sum(img.width for _, img in pil_views) + gap * (len(pil_views) - 1)
    canvas = Image.new("RGB", (total_w, max_h + header_px), color=(22, 24, 28))
    draw = ImageDraw.Draw(canvas)
    x = 0
    for name, img in pil_views:
        label = VIEW_TITLES.get(name, name.upper())
        draw.text((x + 8, 6), label, fill=(240, 240, 245))
        canvas.paste(img, (x, header_px))
        x += img.width + gap
    return [canvas]


def select_candidates(
    vocab: list[str], instruction: str, scope: str = "full"
) -> list[str]:
    """Return ordered list of candidate subgoals shown to the VLM.

    - scope='full': all subgoals in `vocab` (strictest setting).
    - scope='relevant': keeps only subgoals whose object/bin/drawer keywords
      appear in `instruction` (pure function of g and Z; zero privileged state).
    """
    if scope == "full":
        return list(vocab)
    if scope != "relevant":
        raise ValueError(f"Unknown candidate scope: {scope!r}")

    instr_words = set(instruction.replace(",", " ").lower().split())
    has_clear = any(z.lower().startswith("clear ") for z in vocab)
    filtered: list[str] = []
    for z in vocab:
        parts = z.lower().split()
        if not parts:
            continue
        if parts[0] == "pick" and len(parts) >= 2:
            # When clearing blockers is possible, any cube color may be a blocker.
            if has_clear or parts[1] in instr_words:
                filtered.append(z)
        elif parts[0] == "stack" and len(parts) >= 4:
            if parts[1] in instr_words and parts[3] in instr_words:
                filtered.append(z)
        elif parts[0] == "put" and len(parts) >= 5:
            if parts[1] in instr_words and parts[3] in instr_words:
                filtered.append(z)
        elif parts[0] in ("clear", "open", "close") and len(parts) >= 2:
            if parts[0] == "clear" or parts[1] in instr_words:
                filtered.append(z)
    return filtered if filtered else list(vocab)


def _option_ids(n: int) -> tuple[str, ...]:
    """Use A-Z for <=26 options and 1-based numbers for >26 (e.g. 28-subgoal drawer vocab)."""
    if n <= len(OPTION_LETTERS):
        return OPTION_LETTERS[:n]
    return tuple(str(i + 1) for i in range(n))


def format_gripper_hint(
    gripper_hint: str = "none",
    held_color: str | None = None,
) -> str:
    """Build optional proprioceptive gripper-state hint block for the VLM prompt."""
    if gripper_hint not in GRIPPER_HINT_MODES:
        raise ValueError(
            f"Unknown gripper_hint={gripper_hint!r}; expected one of {GRIPPER_HINT_MODES}"
        )
    if gripper_hint == "none":
        return ""
    if gripper_hint == "binary":
        if held_color is not None:
            return (
                "Robot proprioception (ground-truth gripper sensor): "
                "The gripper is CLOSED and currently holding a cube. "
                "Use the images to identify which colored cube is held; do NOT answer Held: none."
            )
        return (
            "Robot proprioception (ground-truth gripper sensor): "
            "The gripper is OPEN and EMPTY (not holding any cube). "
            "Therefore Held MUST be `none`."
        )
    # gripper_hint == "color"
    if held_color is not None:
        return (
            f"Robot gripper state (ground-truth): The gripper is currently holding the {held_color} cube. "
            f"Therefore Held MUST be `{held_color}`."
        )
    return (
        "Robot gripper state (ground-truth): The gripper is EMPTY (not holding any cube). "
        "Therefore Held MUST be `none`."
    )


def build_vlm_prompt(
    instruction: str,
    candidates: list[str],
    num_views: int = 2,
    cot: bool = True,
    gripper_hint: str = "none",
    held_color: str | None = None,
) -> str:
    """Build a structured multiple-choice supervision prompt."""
    if not candidates:
        raise ValueError("Candidate subgoal list must be non-empty.")
    hint_block = format_gripper_hint(gripper_hint, held_color)
    opt_ids = _option_ids(len(candidates))
    use_letters = len(candidates) <= len(OPTION_LETTERS)
    options_block = "\n".join(
        f"{opt_ids[i]}. {z}" for i, z in enumerate(candidates)
    )
    has_clear = any(z.startswith("clear ") for z in candidates)
    has_drawer = any("drawer" in z for z in candidates)
    view_desc = (
        "You are given two simultaneous views of the scene: "
        "the first (LEFT) is a front 3/4 oblique view (best for vertical height, stacking, and checking "
        "whether a cube is lifted off the table between the Panda fingers); "
        "the second (RIGHT) is a top-down overhead view (best for XY layout and colored target bins)."
        if num_views >= 2
        else "You are given a camera view of the tabletop manipulation scene."
    )
    if gripper_hint == "none":
        gripper_rule = (
            "1. GRIPPER CHECK: Look closely at the two gray Panda gripper fingers. "
            "A cube is HELD if a colored cube sits pinched between the closed fingers "
            "(either lifted above the table or grasped tightly at table level). "
            "If the fingers are open/empty with only empty space between them, Held is `none`."
        )
    else:
        gripper_rule = (
            "1. GRIPPER CHECK: Trust the robot gripper sensor/state given above "
            "(do not override it from visual occlusion between the gripper fingers)."
        )
    rule_lines = [
        "Decision rules (follow strictly in order):",
        gripper_rule,
        "2. STEP 1 CHECK: Look carefully at BOTH views to check whether Step 1 of the instruction is ALREADY completed (its cube is resting squarely on top of its target cube or inside its target colored bin, and released from the gripper).",
        "3. ACTIVE STEP: Work on Step 1 if Step 1 is NOT done; otherwise move on to Step 2.",
    ]
    if has_clear:
        rule_lines.append(
            "   - Blocker rule: If a cube needed for the active step has another cube resting on top of it, first `pick <blocker> cube`, then `clear <blocker> to table`."
        )
    if has_drawer:
        rule_lines.append(
            "   - Drawer rule: To store a cube in a drawer, first `open <color> drawer` if closed, then `pick <cube> cube`, `put <cube> in <color> drawer`, and `close <color> drawer` before stacking."
        )
    rule_lines.extend([
        "4. SUBGOAL RULE: For the active step, if its source cube IS currently held in the gripper, choose the place/stack/put subgoal for that cube; otherwise (if Held is `none` or the wrong cube), you MUST choose `pick <source_cube> cube`.",
    ])
    rules = "\n".join(rule_lines)
    choice_spec = (
        f"single letter {opt_ids[0]}-{opt_ids[-1]}"
        if use_letters
        else f"single integer {opt_ids[0]}-{opt_ids[-1]}"
    )
    if cot:
        fmt = (
            "Respond in exactly 4 short lines:\n"
            "Held: none (or a single cube color: red, green, blue, yellow — never an option letter)\n"
            "Step1Done: yes or no\n"
            "NextSubgoal: <exact subgoal phrase from the list>\n"
            f"Choice: <{choice_spec}>"
        )
    else:
        fmt = f"Respond with ONLY one line:\nChoice: <{choice_spec}>"

    hint_section = f"\n\n{hint_block}" if hint_block else ""
    return (
        f"You are supervising a Panda robot arm on a tabletop task.\n"
        f"{view_desc}\n\n"
        f'Task instruction: "{instruction}"{hint_section}\n\n'
        f"{rules}\n\n"
        f"Valid next subgoals:\n{options_block}\n\n"
        f"{fmt}"
    )


def parse_vlm_choice(raw_text: str, candidates: list[str]) -> tuple[str | None, bool]:
    """Parse VLM output into a candidate subgoal; returns (subgoal_or_None, parse_ok)."""
    if not raw_text or not candidates:
        return None, False
    opt_ids = _option_ids(len(candidates))
    use_letters = len(candidates) <= len(OPTION_LETTERS)
    id_to_subgoal = {opt_ids[i]: candidates[i] for i in range(len(candidates))}

    # 1. Explicit "NextSubgoal: <exact candidate>" avoids letter-index slips in long vocabs.
    sorted_cands = sorted(candidates, key=len, reverse=True)
    next_matches = re.findall(r"nextsubgoal\s*[:=\-]\s*(.+)", raw_text, flags=re.IGNORECASE)
    for nm in reversed(next_matches):
        nm_lower = nm.strip().lower()
        for z in sorted_cands:
            if z.lower() in nm_lower:
                return z, True

    # 2. Explicit "Choice: X" pattern (tolerate markdown bold/brackets/punctuation).
    tok_pat = r"([A-Za-z])" if use_letters else r"(\d{1,2})"
    matches = re.findall(
        rf"choice\s*[:=\-]\s*[\*`\[\(\s]*{tok_pat}(?:\b|[\.\)\]\*`])",
        raw_text,
        flags=re.IGNORECASE,
    )
    for m in reversed(matches):
        key = m.upper() if use_letters else str(int(m))
        if key in id_to_subgoal:
            return id_to_subgoal[key], True

    # 3. Exact subgoal text match (prefer last line, then anywhere; longest phrase first).
    lines = [ln.strip() for ln in raw_text.strip().splitlines() if ln.strip()]
    if lines:
        last_lower = lines[-1].lower()
        for z in sorted_cands:
            if z.lower() in last_lower:
                return z, True
        # Bare option ID on final line (e.g. "B", "B.", "14", "14.").
        bare = re.fullmatch(rf"[\*`\[\(\s]*{tok_pat}[\.\)\]\*`\s]*", lines[-1])
        if bare:
            key = bare.group(1).upper() if use_letters else str(int(bare.group(1)))
            if key in id_to_subgoal:
                return id_to_subgoal[key], True

    full_lower = raw_text.lower()
    for z in sorted_cands:
        if z.lower() in full_lower:
            return z, True

    return None, False


def annotate_debug_image(
    image: Image.Image,
    instruction: str,
    z_true: str,
    z_pred: str,
    z_learner: str = "",
    raw_text: str = "",
) -> Image.Image:
    """Append a readable diagnostic footer strip for qualitative error inspection."""
    footer_h = 74
    out = Image.new("RGB", (image.width, image.height + footer_h), color=(18, 20, 24))
    out.paste(image, (0, 0))
    draw = ImageDraw.Draw(out)
    ok = z_true == z_pred
    status_color = (90, 220, 120) if ok else (245, 95, 95)
    status = "MATCH" if ok else "MISMATCH"
    y0 = image.height + 6
    draw.text((8, y0), f"[{status}] g: {instruction}", fill=status_color)
    draw.text(
        (8, y0 + 18),
        f"true: {z_true} | vlm: {z_pred}" + (f" | learner: {z_learner}" if z_learner else ""),
        fill=(235, 235, 240),
    )
    compact_raw = " / ".join(ln.strip() for ln in raw_text.strip().splitlines()[:3])
    draw.text((8, y0 + 38), f"raw: {compact_raw[:105]}", fill=(185, 190, 200))
    return out


class LocalHFVLMBackend:
    """Offline-safe local HuggingFace VLM backend (Qwen2.5-VL, Qwen2-VL, Gemma3, etc.)."""

    def __init__(
        self,
        model_id: str = DEFAULT_VLM_MODEL,
        device: str | None = None,
        dtype: str = "bf16",
        max_new_tokens: int = 96,
        offline: bool | None = None,
    ):
        import torch
        from transformers import AutoProcessor

        try:
            from transformers import AutoModelForImageTextToText as AutoVLM
        except ImportError:
            from transformers import AutoModelForVision2Seq as AutoVLM

        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_new_tokens = int(max_new_tokens)
        if offline is None:
            offline = os.environ.get("HF_HUB_OFFLINE", "0") == "1"
        self.offline = bool(offline)

        if self.device.startswith("cuda"):
            torch_dtype = torch.bfloat16 if dtype == "bf16" else torch.float16
        else:
            torch_dtype = torch.float32

        self.processor = AutoProcessor.from_pretrained(
            model_id, local_files_only=self.offline
        )
        self.model = (
            AutoVLM.from_pretrained(
                model_id,
                torch_dtype=torch_dtype,
                local_files_only=self.offline,
            )
            .to(self.device)
            .eval()
        )
        self._torch = torch

    def _build_inputs(self, images: list[Image.Image], prompt: str, assistant_prefix: str = ""):
        content: list[dict[str, Any]] = [{"type": "image", "image": img} for img in images]
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        if assistant_prefix:
            text = text + assistant_prefix
        inputs = self.processor(
            text=[text],
            images=images,
            padding=True,
            return_tensors="pt",
        )
        return inputs.to(self.device)

    def _logprob_tiebreak(
        self, images: list[Image.Image], prompt: str, candidates: list[str]
    ) -> str:
        """Single forward pass over option IDs when free generation fails."""
        torch = self._torch
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        opt_ids = _option_ids(len(candidates))
        inputs = self._build_inputs(images, prompt, assistant_prefix="Choice: ")
        with torch.inference_mode():
            logits = self.model(**inputs).logits[0, -1]
        best_idx = 0
        best_score = float("-inf")
        for i, opt in enumerate(opt_ids):
            toks = tokenizer.encode(opt, add_special_tokens=False)
            if not toks:
                continue
            score = float(logits[toks[0]].item())
            if score > best_score:
                best_score = score
                best_idx = i
        return candidates[best_idx]

    def predict(
        self, images: list[Image.Image], prompt: str, candidates: list[str]
    ) -> dict[str, Any]:
        torch = self._torch
        t0 = time.perf_counter()
        inputs = self._build_inputs(images, prompt)
        prompt_len = int(inputs["input_ids"].shape[1])
        with torch.inference_mode():
            gen_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        new_ids = gen_ids[:, prompt_len:]
        raw_text = self.processor.batch_decode(
            new_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()

        subgoal, parse_ok = parse_vlm_choice(raw_text, candidates)
        if subgoal is None:
            subgoal = self._logprob_tiebreak(images, prompt, candidates)
        latency = time.perf_counter() - t0
        return {
            "subgoal": subgoal,
            "raw_text": raw_text,
            "parse_ok": parse_ok,
            "latency_s": round(latency, 4),
            "prompt_tokens": prompt_len,
            "gen_tokens": int(new_ids.shape[1]),
        }


class HTTPVLMBackend:
    """Client for `tools/vlm_server.py` so multiple workers share one GPU VLM."""

    def __init__(self, url: str, timeout: float = 120.0):
        self.url = url.rstrip("/") + "/predict"
        self.timeout = float(timeout)
        # Bypass environment HTTP proxies for local loopback VLM servers.
        is_local = any(h in self.url for h in ("127.0.0.1", "localhost", "[::1]"))
        self._opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler({}))
            if is_local
            else urllib.request.build_opener()
        )

    def predict(
        self, images: list[Image.Image], prompt: str, candidates: list[str]
    ) -> dict[str, Any]:
        encoded_imgs: list[str] = []
        for img in images:
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            encoded_imgs.append(base64.b64encode(buf.getvalue()).decode("ascii"))
        payload = json.dumps(
            {
                "images_b64": encoded_imgs,
                "prompt": prompt,
                "candidates": candidates,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            self.url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with self._opener.open(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if "latency_s" not in data:
            data["latency_s"] = round(time.perf_counter() - t0, 4)
        return data


class OpenAICompatVLMBackend:
    """Optional API backend for OpenAI-compatible or Gemini OpenAI-compat endpoints."""

    def __init__(
        self,
        model_id: str,
        api_base: str,
        api_key: str | None = None,
        max_new_tokens: int = 96,
        timeout: float = 60.0,
    ):
        self.model_id = model_id
        base = api_base.rstrip("/")
        self.url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
        self.api_key = (
            api_key
            or os.environ.get("VLM_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or os.environ.get("GEMINI_API_KEY")
            or ""
        )
        self.max_new_tokens = int(max_new_tokens)
        self.timeout = float(timeout)

    def build_payload(self, images: list[Image.Image], prompt: str) -> dict[str, Any]:
        content: list[dict[str, Any]] = []
        for img in images:
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}"},
                }
            )
        content.append({"type": "text", "text": prompt})
        return {
            "model": self.model_id,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.0,
            "max_tokens": self.max_new_tokens,
        }

    def predict(
        self, images: list[Image.Image], prompt: str, candidates: list[str]
    ) -> dict[str, Any]:
        payload = json.dumps(self.build_payload(images, prompt)).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            self.url, data=payload, headers=headers, method="POST"
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        latency = time.perf_counter() - t0
        raw_text = str(data["choices"][0]["message"]["content"]).strip()
        subgoal, parse_ok = parse_vlm_choice(raw_text, candidates)
        return {
            "subgoal": subgoal or candidates[0],
            "raw_text": raw_text,
            "parse_ok": parse_ok,
            "latency_s": round(latency, 4),
        }


@dataclass
class VLMStats:
    total_queries: int = 0
    correct_queries: int = 0
    parse_failures: int = 0
    total_latency_s: float = 0.0
    saved_images: int = 0

    def summary(self) -> dict[str, float]:
        n = max(self.total_queries, 1)
        return {
            "vlm_queries": self.total_queries,
            "vlm_acc": round(self.correct_queries / n, 4) if self.total_queries else float("nan"),
            "vlm_parse_fail_rate": round(self.parse_failures / n, 4) if self.total_queries else float("nan"),
            "vlm_mean_latency_s": round(self.total_latency_s / n, 4) if self.total_queries else float("nan"),
        }


class VLMOracle:
    """Drop-in visual supervisor implementing `.query(env) -> str` like LanguageOracle."""

    def __init__(
        self,
        vocab: list[str],
        backend: Any = None,
        model_id: str = DEFAULT_VLM_MODEL,
        server_url: str | None = None,
        api_base: str | None = None,
        api_key: str | None = None,
        views: tuple[str, ...] = ("front_view", "top_view"),
        layout: str = "stitched",
        candidate_scope: str = "full",
        cot: bool = True,
        gripper_hint: str = "none",
        max_new_tokens: int = 112,
        device: str | None = None,
        save_image_dir: str | None = None,
        save_max_images: int = 20,
    ):
        if gripper_hint not in GRIPPER_HINT_MODES:
            raise ValueError(
                f"Unknown gripper_hint={gripper_hint!r}; expected one of {GRIPPER_HINT_MODES}"
            )
        self.vocab = list(vocab)
        self.model_id = model_id
        self.views = tuple(views)
        self.layout = layout
        self.candidate_scope = candidate_scope
        self.cot = bool(cot)
        self.gripper_hint = gripper_hint
        self.save_image_dir = save_image_dir
        self.save_max_images = int(save_max_images)
        self.stats = VLMStats()
        self.last_meta: dict[str, Any] = {}

        if backend is not None:
            self.backend = backend
        elif server_url:
            self.backend = HTTPVLMBackend(server_url)
        elif api_base:
            self.backend = OpenAICompatVLMBackend(
                model_id=model_id,
                api_base=api_base,
                api_key=api_key,
                max_new_tokens=max_new_tokens if cot else 16,
            )
        else:
            self.backend = LocalHFVLMBackend(
                model_id=model_id,
                device=device,
                max_new_tokens=max_new_tokens if cot else 16,
            )

    @property
    def tag(self) -> str:
        short = self.model_id.split("/")[-1]
        if self.gripper_hint == "binary":
            return f"vlm_grip:{short}"
        if self.gripper_hint == "color":
            return f"vlm_held:{short}"
        return f"vlm:{short}"

    def query_from_views(
        self,
        views: dict[str, np.ndarray],
        instruction: str,
        vocab: list[str] | None = None,
        z_true: str | None = None,
        z_learner: str = "",
        held_color: str | None = None,
    ) -> str:
        cand_vocab = list(vocab) if vocab is not None else self.vocab
        candidates = select_candidates(cand_vocab, instruction, scope=self.candidate_scope)
        images = compose_views_image(views, view_order=self.views, layout=self.layout)
        prompt = build_vlm_prompt(
            instruction,
            candidates,
            num_views=len(self.views),
            cot=self.cot,
            gripper_hint=self.gripper_hint,
            held_color=held_color,
        )
        res = self.backend.predict(images, prompt, candidates)
        pred = str(res["subgoal"])
        if pred not in cand_vocab:
            pred = candidates[0]
            res["parse_ok"] = False

        self.stats.total_queries += 1
        if z_true is not None and pred == z_true:
            self.stats.correct_queries += 1
        if not res.get("parse_ok", True):
            self.stats.parse_failures += 1
        self.stats.total_latency_s += float(res.get("latency_s", 0.0))

        self.last_meta = {
            "vlm_latency_s": float(res.get("latency_s", 0.0)),
            "vlm_parse_ok": int(bool(res.get("parse_ok", True))),
            "vlm_raw": str(res.get("raw_text", "")),
            "vlm_candidates": len(candidates),
        }

        if self.save_image_dir and self.stats.saved_images < self.save_max_images:
            # Prioritize mismatches once we've saved a few matches too.
            is_mismatch = z_true is not None and pred != z_true
            if is_mismatch or self.stats.saved_images < max(4, self.save_max_images // 4):
                os.makedirs(self.save_image_dir, exist_ok=True)
                ann = annotate_debug_image(
                    images[0],
                    instruction=instruction,
                    z_true=z_true or "?",
                    z_pred=pred,
                    z_learner=z_learner,
                    raw_text=str(res.get("raw_text", "")),
                )
                kind = "err" if is_mismatch else "ok"
                fname = f"q{self.stats.total_queries:04d}_{kind}.png"
                ann.save(os.path.join(self.save_image_dir, fname))
                self.stats.saved_images += 1
        return pred

    def query(self, env, z_learner: str = "") -> str:
        u = env.unwrapped
        views = u.render_views(self.views)
        z_true, _ = u.oracle_subgoal()
        held_color = u.grasped_color() if hasattr(u, "grasped_color") else None
        return self.query_from_views(
            views=views,
            instruction=u.instruction,
            vocab=list(u.vocab),
            z_true=z_true,
            z_learner=z_learner,
            held_color=held_color,
        )
