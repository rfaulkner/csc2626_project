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
    filtered: list[str] = []
    for z in vocab:
        parts = z.lower().split()
        if not parts:
            continue
        if parts[0] == "pick" and len(parts) >= 2:
            if parts[1] in instr_words:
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


def build_vlm_prompt(
    instruction: str,
    candidates: list[str],
    num_views: int = 2,
    cot: bool = True,
) -> str:
    """Build a structured multiple-choice supervision prompt (zero privileged state)."""
    if len(candidates) > len(OPTION_LETTERS):
        raise ValueError(
            f"Too many candidates ({len(candidates)}) for single-letter options (max 26)."
        )
    options_block = "\n".join(
        f"{OPTION_LETTERS[i]}. {z}" for i, z in enumerate(candidates)
    )
    view_desc = (
        "The image shows two simultaneous views of the scene: "
        "LEFT is a front 3/4 oblique view (best for vertical stacking and checking "
        "whether a cube is gripped between the Panda fingers); "
        "RIGHT is a top-down overhead view (best for XY layout and colored target bins)."
        if num_views >= 2
        else "The image shows a camera view of the tabletop manipulation scene."
    )
    rules = (
        "Rules:\n"
        "- Follow the instruction strictly in order: complete the first step before starting the second.\n"
        "- A cube is HELD only if it is clamped between the robot's two gripper fingers.\n"
        "- A placement/stack step is COMPLETE only if the cube rests squarely on its target AND is released.\n"
        "- If the next required cube is NOT currently held, choose `pick <color> cube`.\n"
        "- If the next required cube IS currently held, choose the place/stack subgoal for that cube."
    )
    if cot:
        fmt = (
            "Respond in exactly 3 short lines:\n"
            "Held: <color of cube gripped between fingers, or none>\n"
            "Progress: <step 1 done? yes/no; step 2 done? yes/no>\n"
            f"Choice: <single letter A-{OPTION_LETTERS[len(candidates) - 1]}>"
        )
    else:
        fmt = f"Respond with ONLY one line:\nChoice: <single letter A-{OPTION_LETTERS[len(candidates) - 1]}>"

    return (
        f"You are supervising a Panda robot arm on a tabletop task.\n"
        f"{view_desc}\n\n"
        f'Task instruction: "{instruction}"\n\n'
        f"{rules}\n\n"
        f"Valid next subgoals:\n{options_block}\n\n"
        f"{fmt}"
    )


def parse_vlm_choice(raw_text: str, candidates: list[str]) -> tuple[str | None, bool]:
    """Parse VLM output into a candidate subgoal; returns (subgoal_or_None, parse_ok)."""
    if not raw_text or not candidates:
        return None, False
    n = len(candidates)
    valid_letters = OPTION_LETTERS[:n]
    letter_to_subgoal = {valid_letters[i]: candidates[i] for i in range(n)}

    # 1. Explicit "Choice: X" pattern (tolerate markdown bold/brackets/punctuation).
    matches = re.findall(
        r"choice\s*[:=\-]\s*[\*`\[\(\s]*([A-Za-z])(?:\b|[\.\)\]\*`])",
        raw_text,
        flags=re.IGNORECASE,
    )
    for m in reversed(matches):
        key = m.upper()
        if key in letter_to_subgoal:
            return letter_to_subgoal[key], True

    # 2. Exact subgoal text match (prefer last line, then anywhere; longest phrase first).
    lines = [ln.strip() for ln in raw_text.strip().splitlines() if ln.strip()]
    sorted_cands = sorted(candidates, key=len, reverse=True)
    if lines:
        last_lower = lines[-1].lower()
        for z in sorted_cands:
            if z.lower() in last_lower:
                return z, True
        # Bare single option letter on final line (e.g. "B" or "B.").
        bare = re.fullmatch(r"[\*`\[\(\s]*([A-Za-z])[\.\)\]\*`\s]*", lines[-1])
        if bare and bare.group(1).upper() in letter_to_subgoal:
            return letter_to_subgoal[bare.group(1).upper()], True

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
        """Single forward pass over single-letter option IDs when free generation fails."""
        torch = self._torch
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        inputs = self._build_inputs(images, prompt, assistant_prefix="Choice: ")
        with torch.inference_mode():
            logits = self.model(**inputs).logits[0, -1]
        best_idx = 0
        best_score = float("-inf")
        for i in range(len(candidates)):
            letter = OPTION_LETTERS[i]
            toks = tokenizer.encode(letter, add_special_tokens=False)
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
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if "latency_s" not in data:
            data["latency_s"] = round(time.perf_counter() - t0, 4)
        return data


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
        views: tuple[str, ...] = ("front_view", "top_view"),
        layout: str = "stitched",
        candidate_scope: str = "full",
        cot: bool = True,
        max_new_tokens: int = 96,
        device: str | None = None,
        save_image_dir: str | None = None,
        save_max_images: int = 20,
    ):
        self.vocab = list(vocab)
        self.model_id = model_id
        self.views = tuple(views)
        self.layout = layout
        self.candidate_scope = candidate_scope
        self.cot = bool(cot)
        self.save_image_dir = save_image_dir
        self.save_max_images = int(save_max_images)
        self.stats = VLMStats()
        self.last_meta: dict[str, Any] = {}

        if backend is not None:
            self.backend = backend
        elif server_url:
            self.backend = HTTPVLMBackend(server_url)
        else:
            self.backend = LocalHFVLMBackend(
                model_id=model_id,
                device=device,
                max_new_tokens=max_new_tokens if cot else 16,
            )

    @property
    def tag(self) -> str:
        short = self.model_id.split("/")[-1]
        return f"vlm:{short}"

    def query_from_views(
        self,
        views: dict[str, np.ndarray],
        instruction: str,
        vocab: list[str] | None = None,
        z_true: str | None = None,
        z_learner: str = "",
    ) -> str:
        cand_vocab = list(vocab) if vocab is not None else self.vocab
        candidates = select_candidates(cand_vocab, instruction, scope=self.candidate_scope)
        images = compose_views_image(views, view_order=self.views, layout=self.layout)
        prompt = build_vlm_prompt(
            instruction, candidates, num_views=len(self.views), cot=self.cot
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
        return self.query_from_views(
            views=views,
            instruction=u.instruction,
            vocab=list(u.vocab),
            z_true=z_true,
            z_learner=z_learner,
        )
