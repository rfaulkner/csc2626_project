"""Hierarchical policy: Subgoal Transformer pi_h + FiLM-CLIP Diffusion Policy pi_l."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from envs import BIN_COLORS, COLORS, DRAWER_COLORS, NONE_SUBGOAL

INSTR_TOKENS_V2: tuple[str, ...] = (
    "stack",
    "put",
    "pick",
    "on",
    "in",
    "bin",
    "cube",
    "then",
    *COLORS,
)
INSTR_TOKENS: tuple[str, ...] = (
    *INSTR_TOKENS_V2,
    "clear",
    "to",
    "table",
    "open",
    "close",
    "drawer",
    "store",
    "and",
    *DRAWER_COLORS,
)
SUBGOAL_VERBS: tuple[str, ...] = ("pick", "stack", "put", "clear", "open", "close")
_VERB_TO_IDX = {v: i for i, v in enumerate(SUBGOAL_VERBS)}


def parse_subgoal(z: str) -> tuple[str, str | None, str | None, bool]:
    """Parse subgoal phrase into (verb, src_entity, dst_entity, supervise_both)."""
    parts = z.split()
    if not parts:
        return "", None, None, False
    verb = parts[0]
    if verb == "pick" and len(parts) >= 2:
        return "pick", parts[1], parts[1], True
    if verb == "stack" and len(parts) >= 4:
        return "stack", parts[1], parts[3], False
    if verb == "clear" and len(parts) >= 2:
        return "clear", parts[1], "table", False
    if verb == "put" and len(parts) >= 5:
        if parts[4] == "bin":
            return "put", parts[1], f"bin_{parts[3]}", False
        if parts[4] == "drawer":
            return "put", parts[1], f"{parts[3]}_interior", False
    if verb == "open" and len(parts) >= 3 and parts[2] == "drawer":
        h = f"{parts[1]}_handle"
        return "open", h, h, True
    if verb == "close" and len(parts) >= 3 and parts[2] == "drawer":
        h = f"{parts[1]}_handle"
        return "close", h, h, True
    return verb, None, None, False


def slot_gate_targets(
    vocab: list[str],
    mode: str = "dst",
    slot_names: tuple[str, ...] = COLORS,
) -> torch.Tensor:
    """(V, 2) target slot indices for pi_l's (src, dst) gate, -1 where unsupervised.

    Slots are the environment's physical object slots (`slot_names`, matching
    the state layout) plus the learned goal anchor at index `len(slot_names)`.
    Single-object skills (`pick`, `open`, `close`) supervise both slots.
    Two-object skills (`stack`, `put`, `clear`) supervise according to `mode`:
    - "full": both (src, dst)
    - "dst":  only dst (src is left to diffusion loss; best default)
    - "pick": neither (only single-object skills supervised)
    """
    slot = {name: i for i, name in enumerate(slot_names)}
    anchor = len(slot_names)
    out = torch.full((len(vocab), 2), -1, dtype=torch.long)
    for i, z in enumerate(vocab):
        _, src, dst, single_obj = parse_subgoal(z)
        if src is None or src not in slot:
            continue
        src_idx = slot[src]
        dst_idx = slot[dst] if (dst is not None and dst in slot) else anchor
        out[i] = torch.tensor([src_idx, dst_idx], dtype=torch.long)
        if not single_obj:
            if mode == "pick":
                out[i] = -1
            elif mode == "dst":
                out[i, 0] = -1
    return out


def cosine_beta_schedule(steps: int, s: float = 0.008) -> torch.Tensor:
    t = torch.linspace(0, steps, steps + 1, dtype=torch.float64) / steps
    alphas_bar = torch.cos((t + s) / (1.0 + s) * (math.pi / 2.0)) ** 2
    alphas_bar = alphas_bar / alphas_bar[0]
    betas = 1.0 - (alphas_bar[1:] / alphas_bar[:-1])
    return betas.clamp(1e-4, 0.85).float()


def encode_subgoal_tokens(
    vocab: list[str],
    slot_names: tuple[str, ...] = COLORS,
    legacy_v2: bool = False,
) -> torch.Tensor:
    """Compositional token indicators for subgoals in `vocab`."""
    if legacy_v2:
        feats = torch.zeros(len(vocab), 11, dtype=torch.float32)
        for i, z in enumerate(vocab):
            parts = z.split()
            if parts[0] == "pick":
                feats[i, 0] = 1.0
                feats[i, 3 + COLORS.index(parts[1])] = 1.0
            elif parts[0] == "stack":
                feats[i, 1] = 1.0
                feats[i, 3 + COLORS.index(parts[1])] = 1.0
                feats[i, 7 + COLORS.index(parts[3])] = 1.0
            elif parts[0] == "put":
                feats[i, 2] = 1.0
                feats[i, 3 + COLORS.index(parts[1])] = 1.0
                feats[i, 7 + BIN_COLORS.index(parts[3])] = 1.0
        return feats

    entities = (*slot_names, *(f"bin_{b}" for b in BIN_COLORS), "table")
    ent_to_idx = {e: idx for idx, e in enumerate(entities)}
    nv = len(SUBGOAL_VERBS)
    ne = len(entities)
    feats = torch.zeros(len(vocab), nv + 2 * ne, dtype=torch.float32)
    for i, z in enumerate(vocab):
        verb, src, dst, _ = parse_subgoal(z)
        if verb in _VERB_TO_IDX:
            feats[i, _VERB_TO_IDX[verb]] = 1.0
        if src in ent_to_idx:
            feats[i, nv + ent_to_idx[src]] = 1.0
        if dst in ent_to_idx:
            feats[i, nv + ne + ent_to_idx[dst]] = 1.0
    return feats


def encode_instruction_tokens(
    texts: list[str],
    clause_words: int = 6,
    num_clauses: int = 2,
    instr_tokens: tuple[str, ...] = INSTR_TOKENS,
) -> torch.Tensor:
    """Clause-aligned word one-hot tensor (B, num_clauses * clause_words * |V|) for g."""
    tok_to_idx = {w: i for i, w in enumerate(instr_tokens)}
    v = len(instr_tokens)
    out = torch.zeros(len(texts), num_clauses, clause_words, v, dtype=torch.float32)
    for b, txt in enumerate(texts):
        cleaned = txt.replace(",", " ")
        clauses = cleaned.split(" then ", max(num_clauses - 1, 0))
        for c_idx, clause in enumerate(clauses[:num_clauses]):
            for pos, w in enumerate(clause.split()[:clause_words]):
                if w in tok_to_idx:
                    out[b, c_idx, pos, tok_to_idx[w]] = 1.0
    return out.reshape(len(texts), num_clauses * clause_words * v)


class TextEncoder:
    """Frozen CLIP text encoder with caching and deterministic offline fallback."""

    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        cache_path: str = "data/clip_cache.pt",
        mode: str = "clip",
        device: str = "cpu",
    ):
        self.model_name = model_name
        self.cache_path = cache_path
        self.mode = mode
        self.device = device
        self.emb_dim = 512
        self._cache: dict[str, torch.Tensor] = {}
        self._tokenizer = None
        self._model = None
        if cache_path and os.path.exists(cache_path):
            loaded = torch.load(cache_path, map_location="cpu", weights_only=True)
            self._cache = {k: v.float() for k, v in loaded.items()}

    def _lazy_load_clip(self) -> bool:
        if self._model is not None:
            return True
        if self.mode == "hash":
            return False
        try:
            from transformers import AutoTokenizer, CLIPTextModel

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = (
                CLIPTextModel.from_pretrained(self.model_name)
                .to(self.device)
                .eval()
                .requires_grad_(False)
            )
            return True
        except Exception:
            self.mode = "hash"
            return False

    def _hash_embed(self, text: str) -> torch.Tensor:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        seed = int.from_bytes(digest[:8], "little") % (2**31 - 1)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        vec = torch.randn(self.emb_dim, generator=gen)
        return F.normalize(vec, dim=-1)

    @torch.no_grad()
    def encode(self, texts: list[str]) -> torch.Tensor:
        missing = [t for t in set(texts) if t not in self._cache]
        if missing:
            if self._lazy_load_clip():
                toks = self._tokenizer(
                    missing, padding=True, truncation=True, return_tensors="pt"
                ).to(self.device)
                pooled = self._model(**toks).pooler_output
                normed = F.normalize(pooled.float(), dim=-1).cpu()
                for t, v in zip(missing, normed):
                    self._cache[t] = v
                if self.cache_path:
                    os.makedirs(os.path.dirname(self.cache_path) or ".", exist_ok=True)
                    tmp_path = f"{self.cache_path}.{os.getpid()}.tmp"
                    torch.save(self._cache, tmp_path)
                    os.replace(tmp_path, self.cache_path)
            else:
                for t in missing:
                    self._cache[t] = self._hash_embed(t)
        return torch.stack([self._cache[t] for t in texts], dim=0).to(self.device)


class StateActionNormalizer:
    """Z-score state normalizer + per-dim [-1, 1] min-max action normalizer."""

    def __init__(self):
        self.mean: torch.Tensor | None = None
        self.std: torch.Tensor | None = None
        self.act_min: torch.Tensor | None = None
        self.act_max: torch.Tensor | None = None

    def fit_state(self, states: torch.Tensor):
        self.mean = states.mean(dim=0)
        self.std = states.std(dim=0).clamp(min=1e-4)

    def fit_action(self, actions: torch.Tensor):
        flat_a = actions.reshape(-1, actions.shape[-1])
        self.act_min = flat_a.amin(dim=0) - 1e-4
        self.act_max = flat_a.amax(dim=0) + 1e-4

    def fit(self, states: torch.Tensor, actions: torch.Tensor | None = None):
        self.fit_state(states)
        if actions is not None:
            self.fit_action(actions)

    def normalize(self, s: torch.Tensor) -> torch.Tensor:
        if self.mean is None or self.std is None:
            return s
        return (s - self.mean.to(s.device)) / self.std.to(s.device)

    def normalize_action(self, a: torch.Tensor) -> torch.Tensor:
        if self.act_min is None or self.act_max is None:
            return a.clamp(-1.0, 1.0)
        lo = self.act_min.to(a.device)
        hi = self.act_max.to(a.device)
        scale = (hi - lo).clamp(min=1e-4)
        return (2.0 * (a - lo) / scale - 1.0).clamp(-1.0, 1.0)

    def unnormalize_action(self, a_norm: torch.Tensor) -> torch.Tensor:
        a_clamped = a_norm.clamp(-1.0, 1.0)
        if self.act_min is None or self.act_max is None:
            return a_clamped
        lo = self.act_min.to(a_clamped.device)
        hi = self.act_max.to(a_clamped.device)
        return 0.5 * (a_clamped + 1.0) * (hi - lo) + lo

    def state_dict(self) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        if self.mean is not None and self.std is not None:
            out["mean"] = self.mean.cpu()
            out["std"] = self.std.cpu()
        if self.act_min is not None and self.act_max is not None:
            out["act_min"] = self.act_min.cpu()
            out["act_max"] = self.act_max.cpu()
        return out

    def load_state_dict(self, d: dict[str, torch.Tensor]):
        if "mean" in d and "std" in d:
            self.mean = d["mean"].float()
            self.std = d["std"].float()
        if "act_min" in d and "act_max" in d:
            self.act_min = d["act_min"].float()
            self.act_max = d["act_max"].float()


class HighLevelTransformer(nn.Module):
    """Categorical subgoal policy pi_h(z | s, g, z_prev) over finite Z."""

    def __init__(
        self,
        state_dim: int,
        clip_dim: int,
        clause_dim: int,
        num_subgoals: int,
        num_clauses: int = 2,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.15,
        legacy_v2: bool = False,
    ):
        super().__init__()
        self.clip_dim = clip_dim
        self.clause_dim = clause_dim
        self.num_clauses = num_clauses
        self.legacy_v2 = legacy_v2
        self.state_proj = nn.Sequential(
            nn.Linear(state_dim, d_model), nn.LayerNorm(d_model)
        )
        self.clip_proj = nn.Sequential(
            nn.Linear(clip_dim, d_model), nn.LayerNorm(d_model), nn.Dropout(0.20)
        )
        if legacy_v2:
            self.clause1_proj = nn.Sequential(
                nn.Linear(clause_dim, d_model), nn.LayerNorm(d_model)
            )
            self.clause2_proj = nn.Sequential(
                nn.Linear(clause_dim, d_model), nn.LayerNorm(d_model)
            )
        else:
            self.clause_projs = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(clause_dim, d_model), nn.LayerNorm(d_model)
                    )
                    for _ in range(num_clauses)
                ]
            )
        self.prev_emb = nn.Embedding(num_subgoals + 1, d_model)
        self.prev_norm = nn.LayerNorm(d_model)
        self.role_emb = nn.Parameter(
            torch.randn(1, 3 + num_clauses, d_model) * 0.02
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, num_subgoals))

    def forward(
        self, s_norm: torch.Tensor, g_emb: torch.Tensor, prev_idx: torch.Tensor
    ) -> torch.Tensor:
        g_clip = g_emb[:, : self.clip_dim]
        tok_list = [self.state_proj(s_norm), self.clip_proj(g_clip)]
        if self.legacy_v2:
            g_c1 = g_emb[:, self.clip_dim : self.clip_dim + self.clause_dim]
            g_c2 = g_emb[:, self.clip_dim + self.clause_dim :]
            tok_list.append(self.clause1_proj(g_c1))
            tok_list.append(self.clause2_proj(g_c2))
        else:
            offset = self.clip_dim
            for proj in self.clause_projs:
                g_ci = g_emb[:, offset : offset + self.clause_dim]
                tok_list.append(proj(g_ci))
                offset += self.clause_dim
        tok_list.append(self.prev_norm(self.prev_emb(prev_idx)))
        tokens = torch.stack(tok_list, dim=1)
        h = self.encoder(tokens + self.role_emb)
        return self.head(h.mean(dim=1))


class FiLMResidualBlock(nn.Module):
    """Feature-wise Linear Modulation block conditioned on (s, CLIP(z), t)."""

    def __init__(self, hidden_dim: int, cond_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.film = nn.Linear(cond_dim, hidden_dim * 2)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = self.norm(x) * (1.0 + gamma) + beta
        h = F.mish(self.fc1(h))
        return x + F.mish(self.fc2(h))


class FiLMDiffusionNet(nn.Module):
    """v-prediction FiLM Diffusion Policy with subgoal-gated isometric object slots."""

    def __init__(
        self,
        state_dim: int,
        subgoal_dim: int,
        action_dim: int = 4,
        horizon: int = 8,
        hidden_dim: int = 256,
        num_blocks: int = 3,
        tok_dim: int = 11,
        num_obj_slots: int = 4,
        extra_state_dim: int = 0,
    ):
        super().__init__()
        self.horizon = horizon
        self.action_dim = action_dim
        self.num_obj_slots = num_obj_slots
        self.extra_state_dim = extra_state_dim
        expected_dim = 25 + 10 * num_obj_slots + extra_state_dim
        self.has_obj_slots = num_obj_slots > 0 and state_dim == expected_dim
        self.num_slots_total = num_obj_slots + 1
        self.tok_dim = tok_dim if subgoal_dim > tok_dim else 0
        flat_dim = horizon * action_dim

        if self.tok_dim > 0:
            clip_dim = subgoal_dim - self.tok_dim
            self.z_clip_proj = nn.Sequential(
                nn.Linear(clip_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.Mish(),
            )
            self.z_tok_proj = nn.Sequential(
                nn.Linear(self.tok_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.Mish(),
            )
            self.z_mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.Mish(),
                nn.Linear(hidden_dim, hidden_dim),
            )
        else:
            self.z_mlp = nn.Sequential(
                nn.Linear(subgoal_dim, hidden_dim),
                nn.Mish(),
                nn.Linear(hidden_dim, hidden_dim),
            )
        if self.has_obj_slots:
            # N physical object slots + 1 subgoal-conditioned virtual goal anchor.
            # Plus residual all-object relative geometry (+ optional extra joint state)
            # so slot_gate cannot collapse to a dead slot.
            self.goal_anchor = nn.Linear(hidden_dim, 3)
            self.slot_gate = nn.Linear(hidden_dim, 2 * self.num_slots_total)
            geom_dim = 24 + 4 * num_obj_slots + extra_state_dim
        else:
            geom_dim = state_dim

        self.state_mlp = nn.Sequential(
            nn.Linear(geom_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.state_film = nn.Linear(hidden_dim, hidden_dim * 2)
        self.time_mlp = nn.Sequential(
            nn.Linear(64, hidden_dim // 2),
            nn.Mish(),
            nn.Linear(hidden_dim // 2, hidden_dim),
        )
        self.cond_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.in_proj = nn.Linear(flat_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [FiLMResidualBlock(hidden_dim, hidden_dim) for _ in range(num_blocks)]
        )
        self.out_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, flat_dim)
        )

    def _sinusoidal_t(self, t: torch.Tensor) -> torch.Tensor:
        half = 32
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device) / (half - 1)
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([args.sin(), args.cos()], dim=-1)

    def _encode_subgoal(self, z_cond: torch.Tensor) -> torch.Tensor:
        if self.tok_dim > 0:
            z_clip = z_cond[:, : -self.tok_dim]
            z_tok = z_cond[:, -self.tok_dim :]
            return self.z_mlp(self.z_clip_proj(z_clip) + self.z_tok_proj(z_tok))
        return self.z_mlp(z_cond)

    def _encode_state(self, s_raw: torch.Tensor, zh: torch.Tensor) -> torch.Tensor:
        if not self.has_obj_slots:
            g, bt = self.state_film(zh).chunk(2, dim=-1)
            return F.mish(self.state_mlp(s_raw) * (1.0 + g) + bt)

        b = s_raw.shape[0]
        n = self.num_obj_slots
        tcp = s_raw[:, 18:21]
        objs_end = 25 + 10 * n
        objs = s_raw[:, 25:objs_end].reshape(b, n, 10)
        obj_pos = objs[:, :, :3]
        obj_rel = objs[:, :, 7:10]

        anchor_pos = self.goal_anchor(zh) * 0.20
        anchor_rel = anchor_pos - tcp
        slots_pos = torch.cat([obj_pos, anchor_pos.unsqueeze(1)], dim=1)
        slots_rel = torch.cat([obj_rel, anchor_rel.unsqueeze(1)], dim=1)

        w = F.softmax(self.slot_gate(zh).view(b, 2, self.num_slots_total), dim=-1)
        sel_pos = torch.einsum("bko,bod->bkd", w, slots_pos)
        sel_rel = torch.einsum("bko,bod->bkd", w, slots_rel)
        src_p, dst_p = sel_pos[:, 0], sel_pos[:, 1]
        src_rel, dst_rel = sel_rel[:, 0], sel_rel[:, 1]
        diff = dst_p - src_p

        d_src_xy = torch.linalg.norm(src_rel[:, :2], dim=-1, keepdim=True) * 10.0
        d_src_z = src_rel[:, 2:3].abs() * 10.0
        d_dst_xy = torch.linalg.norm(diff[:, :2], dim=-1, keepdim=True) * 10.0
        d_dst_z = diff[:, 2:3] * 10.0
        all_obj_rel = obj_rel.reshape(b, 3 * n) * 5.0
        all_obj_z = obj_pos[:, :, 2] * 5.0
        parts = [
            s_raw[:, 7:9] * 25.0,
            tcp * 5.0,
            src_p * 5.0,
            src_rel * 5.0,
            dst_p * 5.0,
            dst_rel * 5.0,
            diff * 5.0,
            d_src_xy,
            d_src_z,
            d_dst_xy,
            d_dst_z,
            all_obj_rel,
            all_obj_z,
        ]
        if self.extra_state_dim > 0:
            parts.append(s_raw[:, objs_end : objs_end + self.extra_state_dim] * 5.0)
        geom = torch.cat(parts, dim=-1)
        sh = self.state_mlp(geom)
        g, bt = self.state_film(zh).chunk(2, dim=-1)
        return F.mish(sh * (1.0 + g) + bt)

    def forward(
        self,
        noisy_chunk: torch.Tensor,
        t: torch.Tensor,
        s_raw: torch.Tensor,
        z_cond: torch.Tensor,
    ) -> torch.Tensor:
        b = noisy_chunk.shape[0]
        zh = self._encode_subgoal(z_cond)
        sf = self._encode_state(s_raw, zh)
        th = self.time_mlp(self._sinusoidal_t(t))
        cond = self.cond_mlp(torch.cat([sf, zh, th], dim=-1))
        h = self.in_proj(noisy_chunk.reshape(b, -1))
        for blk in self.blocks:
            h = blk(h, cond)
        return self.out_proj(h).reshape(b, self.horizon, self.action_dim)


class HierarchicalAgent:
    """Two-level policy (pi_h, pi_l) with v-DDPM training, sampling, and Diff-DAgger score."""

    MODEL_VERSION = 3

    def __init__(
        self,
        state_dim: int,
        vocab: list[str],
        action_dim: int = 4,
        horizon: int = 8,
        exec_steps: int = 4,
        diffusion_steps: int = 16,
        lr: float = 3e-4,
        text_mode: str = "clip",
        cache_path: str = "data/clip_cache.pt",
        device: str = "cpu",
        slot_names: tuple[str, ...] = COLORS,
        extra_state_dim: int = 0,
        max_clauses: int = 2,
        legacy_v2: bool = False,
        instr_tokens: tuple[str, ...] | None = None,
    ):
        self.state_dim = state_dim
        self.vocab = list(vocab)
        self.subgoal_to_idx = {z: i for i, z in enumerate(self.vocab)}
        self.none_idx = len(self.vocab)
        self.action_dim = action_dim
        self.horizon = horizon
        self.exec_steps = exec_steps
        self.diffusion_steps = diffusion_steps
        self.lr = lr
        self.device = device
        self.slot_names = tuple(slot_names)
        self.extra_state_dim = int(extra_state_dim)
        self.max_clauses = int(max_clauses)
        self.legacy_v2 = bool(legacy_v2)
        if instr_tokens is not None:
            self.instr_tokens = tuple(instr_tokens)
        else:
            self.instr_tokens = INSTR_TOKENS_V2 if self.legacy_v2 else INSTR_TOKENS

        self.text_encoder = TextEncoder(
            cache_path=cache_path, mode=text_mode, device=device
        )
        self.clause_words = 6
        self.clause_dim = self.clause_words * len(self.instr_tokens)
        self.instr_tok_dim = self.max_clauses * self.clause_dim
        self.instr_dim = self.text_encoder.emb_dim + self.instr_tok_dim
        z_clip = self.text_encoder.encode(self.vocab)
        z_tok = encode_subgoal_tokens(
            self.vocab, slot_names=self.slot_names, legacy_v2=self.legacy_v2
        ).to(device)
        self.subgoal_tok_dim = int(z_tok.shape[-1])
        self.vocab_embs = torch.cat([z_clip, z_tok], dim=-1)
        self.subgoal_dim = self.vocab_embs.shape[-1]

        # Auxiliary supervision for pi_l's slot gate (see slot_gate_targets). Set the
        # env var CSC2626_GATE_AUX=0 to disable for A/B comparisons.
        self.gate_aux_weight = float(os.environ.get("CSC2626_GATE_AUX", "0.1"))
        self.gate_targets = slot_gate_targets(
            self.vocab,
            os.environ.get("CSC2626_GATE_AUX_MODE", "dst"),
            slot_names=self.slot_names,
        ).to(device)

        self.normalizer = StateActionNormalizer()
        self.ema_rate = 0.995
        self._ema_step = 0
        self.reset_models()

        betas = cosine_beta_schedule(diffusion_steps).to(device)
        self.betas = betas
        self.alphas = 1.0 - betas
        self.alphas_bar = torch.cumprod(self.alphas, dim=0)

    def encode_instructions(self, texts: list[str]) -> torch.Tensor:
        clip_e = self.text_encoder.encode(texts)
        tok_e = encode_instruction_tokens(
            texts,
            clause_words=self.clause_words,
            num_clauses=self.max_clauses,
            instr_tokens=self.instr_tokens,
        ).to(self.device)
        return torch.cat([clip_e, tok_e], dim=-1)

    def reset_high_optimizer(self, lr_scale: float = 1.0):
        """Reset pi_h optimizer (used for both fresh init and warm-start fine-tuning)."""
        self.opt_h = torch.optim.AdamW(
            self.pi_h.parameters(), lr=self.lr * lr_scale, weight_decay=1e-3
        )

    def reset_low_optimizer(self, lr_scale: float = 1.0, sync_from_ema: bool = True):
        """Reset pi_l optimizer (optionally syncing pi_l weights from pi_l_ema for warm-start)."""
        if sync_from_ema:
            self.pi_l.load_state_dict(self.pi_l_ema.state_dict())
            self._ema_step = max(self._ema_step, 200)
        self.opt_l = torch.optim.AdamW(
            self.pi_l.parameters(), lr=self.lr * lr_scale, weight_decay=1e-4
        )

    def reset_high(self, lr_scale: float = 1.0):
        """Reinitialize high-level policy pi_h and its optimizer."""
        self.pi_h = HighLevelTransformer(
            self.state_dim,
            self.text_encoder.emb_dim,
            self.clause_dim,
            len(self.vocab),
            num_clauses=self.max_clauses,
            legacy_v2=self.legacy_v2,
        ).to(self.device)
        self.reset_high_optimizer(lr_scale=lr_scale)

    def reset_low(self, lr_scale: float = 1.0):
        """Reinitialize low-level policy pi_l, its EMA shadow, and its optimizer."""
        self.pi_l = FiLMDiffusionNet(
            self.state_dim,
            self.subgoal_dim,
            self.action_dim,
            self.horizon,
            tok_dim=self.subgoal_tok_dim,
            num_obj_slots=len(self.slot_names),
            extra_state_dim=self.extra_state_dim,
        ).to(self.device)
        self.pi_l_ema = deepcopy(self.pi_l).eval().requires_grad_(False)
        self._ema_step = 0
        self.reset_low_optimizer(lr_scale=lr_scale, sync_from_ema=False)

    def reset_models(self):
        """Reinitialize both levels before retraining from scratch."""
        self.reset_high()
        self.reset_low()

    def encode_prev_subgoal(self, z_prev: str) -> int:
        if z_prev == NONE_SUBGOAL:
            return self.none_idx
        return self.subgoal_to_idx[z_prev]

    def update_high(
        self,
        states: torch.Tensor,
        g_embs: torch.Tensor,
        prev_idxs: torch.Tensor,
        target_idxs: torch.Tensor,
        state_noise: float = 0.02,
        label_smoothing: float = 0.05,
    ) -> float:
        self.pi_h.train()
        s_norm = self.normalizer.normalize(states.to(self.device))
        if state_noise > 0.0:
            s_norm = s_norm + state_noise * torch.randn_like(s_norm)
        logits = self.pi_h(s_norm, g_embs.to(self.device), prev_idxs.to(self.device))
        loss = F.cross_entropy(
            logits, target_idxs.to(self.device), label_smoothing=label_smoothing
        )
        self.opt_h.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.pi_h.parameters(), 1.0)
        self.opt_h.step()
        return float(loss.item())

    def update_low(
        self,
        states: torch.Tensor,
        z_idxs: torch.Tensor,
        action_chunks: torch.Tensor,
    ) -> float:
        self.pi_l.train()
        s_raw = states.to(self.device)
        z_emb = self.vocab_embs[z_idxs.to(self.device)]
        x0 = self.normalizer.normalize_action(action_chunks.to(self.device))
        b = x0.shape[0]
        t = torch.randint(0, self.diffusion_steps, (b,), device=self.device)
        eps = torch.randn_like(x0)
        ab = self.alphas_bar[t].view(b, 1, 1)
        xt = ab.sqrt() * x0 + (1.0 - ab).sqrt() * eps
        v_target = ab.sqrt() * eps - (1.0 - ab).sqrt() * x0
        v_pred = self.pi_l(xt, t, s_raw, z_emb)
        loss = F.mse_loss(v_pred, v_target)
        if self.gate_aux_weight > 0.0 and self.pi_l.has_obj_slots:
            # Point the (src, dst) slot gate at the objects the subgoal names, so it
            # cannot settle on a slot that leaves the target object out.
            gate_logits = self.pi_l.slot_gate(self.pi_l._encode_subgoal(z_emb)).view(
                b * 2, self.pi_l.num_slots_total
            )
            gate_tgt = self.gate_targets[z_idxs.to(self.device)].view(b * 2)
            if bool((gate_tgt >= 0).any()):
                loss = loss + self.gate_aux_weight * F.cross_entropy(
                    gate_logits, gate_tgt, ignore_index=-1
                )
        self.opt_l.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.pi_l.parameters(), 1.0)
        self.opt_l.step()

        self._ema_step += 1
        decay = min(self.ema_rate, (1.0 + self._ema_step) / (10.0 + self._ema_step))
        with torch.no_grad():
            for p, p_ema in zip(self.pi_l.parameters(), self.pi_l_ema.parameters()):
                p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        return float(loss.item())

    @torch.no_grad()
    def predict_subgoal(
        self, state_1d: torch.Tensor, instruction: str, prev_subgoal: str
    ) -> tuple[str, float]:
        self.pi_h.eval()
        s_norm = self.normalizer.normalize(state_1d.unsqueeze(0).to(self.device))
        g_emb = self.encode_instructions([instruction])
        prev_t = torch.tensor(
            [self.encode_prev_subgoal(prev_subgoal)],
            dtype=torch.long,
            device=self.device,
        )
        logits = self.pi_h(s_norm, g_emb, prev_t)[0]
        probs = F.softmax(logits, dim=-1)
        entropy = float(-(probs * (probs + 1e-8).log()).sum().item())
        idx = int(probs.argmax().item())
        return self.vocab[idx], entropy

    @torch.no_grad()
    def sample_chunk(self, state_1d: torch.Tensor, subgoal: str) -> torch.Tensor:
        """Sample an action chunk via v-prediction DDPM posterior."""
        self.pi_l_ema.eval()
        s_raw = state_1d.unsqueeze(0).to(self.device)
        z_emb = self.vocab_embs[self.subgoal_to_idx[subgoal]].unsqueeze(0)
        xt = torch.randn((1, self.horizon, self.action_dim), device=self.device)

        for step in range(self.diffusion_steps - 1, -1, -1):
            t_b = torch.tensor([step], dtype=torch.long, device=self.device)
            ab = self.alphas_bar[step]
            v_pred = self.pi_l_ema(xt, t_b, s_raw, z_emb)
            x0_pred = (ab.sqrt() * xt - (1.0 - ab).sqrt() * v_pred).clamp(-1.0, 1.0)
            if step > 0:
                alpha = self.alphas[step]
                ab_prev = self.alphas_bar[step - 1]
                beta = self.betas[step]
                coef_x0 = ab_prev.sqrt() * beta / (1.0 - ab)
                coef_xt = alpha.sqrt() * (1.0 - ab_prev) / (1.0 - ab)
                post_var = beta * (1.0 - ab_prev) / (1.0 - ab)
                xt = coef_x0 * x0_pred + coef_xt * xt + post_var.sqrt() * torch.randn_like(xt)
            else:
                xt = x0_pred

        return self.normalizer.unnormalize_action(xt[0])

    @torch.no_grad()
    def diffusion_loss_score(
        self,
        state_1d: torch.Tensor,
        subgoal: str,
        generated_chunk: torch.Tensor,
        n_mc: int = 8,
    ) -> float:
        """Diff-DAgger OOD uncertainty score u_l(s) via v-diffusion loss."""
        self.pi_l_ema.eval()
        s_raw = state_1d.unsqueeze(0).to(self.device).expand(n_mc, -1)
        z_emb = (
            self.vocab_embs[self.subgoal_to_idx[subgoal]]
            .unsqueeze(0)
            .expand(n_mc, -1)
        )
        x0 = (
            self.normalizer.normalize_action(generated_chunk.to(self.device))
            .unsqueeze(0)
            .expand(n_mc, -1, -1)
        )
        t = torch.linspace(
            1, self.diffusion_steps - 1, n_mc, device=self.device
        ).long()
        gen = torch.Generator(device=self.device).manual_seed(0)
        eps = torch.randn(x0.shape, generator=gen, device=self.device)
        ab = self.alphas_bar[t].view(n_mc, 1, 1)
        xt = ab.sqrt() * x0 + (1.0 - ab).sqrt() * eps
        v_target = ab.sqrt() * eps - (1.0 - ab).sqrt() * x0
        v_pred = self.pi_l_ema(xt, t, s_raw, z_emb)
        return float(F.mse_loss(v_pred, v_target).item())

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(
            {
                "model_version": 2 if self.legacy_v2 else self.MODEL_VERSION,
                "state_dim": self.state_dim,
                "vocab": self.vocab,
                "action_dim": self.action_dim,
                "horizon": self.horizon,
                "exec_steps": self.exec_steps,
                "diffusion_steps": self.diffusion_steps,
                "slot_names": list(self.slot_names),
                "extra_state_dim": self.extra_state_dim,
                "max_clauses": self.max_clauses,
                "instr_tokens": list(self.instr_tokens),
                "normalizer": self.normalizer.state_dict(),
                "pi_h": self.pi_h.state_dict(),
                "pi_l": self.pi_l.state_dict(),
                "pi_l_ema": self.pi_l_ema.state_dict(),
            },
            path,
        )

    @classmethod
    def load(
        cls,
        path: str,
        text_mode: str = "clip",
        cache_path: str = "data/clip_cache.pt",
        device: str = "cpu",
    ) -> "HierarchicalAgent":
        ckpt = torch.load(path, map_location=device, weights_only=True)
        ver = int(ckpt.get("model_version", 1))
        if ver not in (2, cls.MODEL_VERSION):
            raise RuntimeError(
                f"Checkpoint {path!r} has model_version={ver}, expected 2 or {cls.MODEL_VERSION}. "
                "Please retrain BC checkpoints with train_bc.py."
            )
        legacy_v2 = ver == 2
        agent = cls(
            state_dim=int(ckpt["state_dim"]),
            vocab=list(ckpt["vocab"]),
            action_dim=int(ckpt["action_dim"]),
            horizon=int(ckpt["horizon"]),
            exec_steps=int(ckpt["exec_steps"]),
            diffusion_steps=int(ckpt["diffusion_steps"]),
            text_mode=text_mode,
            cache_path=cache_path,
            device=device,
            slot_names=tuple(ckpt.get("slot_names", COLORS)),
            extra_state_dim=int(ckpt.get("extra_state_dim", 0)),
            max_clauses=int(ckpt.get("max_clauses", 2)),
            legacy_v2=legacy_v2,
            instr_tokens=(
                tuple(ckpt["instr_tokens"])
                if "instr_tokens" in ckpt
                else (INSTR_TOKENS_V2 if legacy_v2 else INSTR_TOKENS)
            ),
        )
        agent.normalizer.load_state_dict(ckpt["normalizer"])
        agent.pi_h.load_state_dict(ckpt["pi_h"])
        agent.pi_l.load_state_dict(ckpt["pi_l"])
        agent.pi_l_ema.load_state_dict(ckpt["pi_l_ema"])
        return agent
