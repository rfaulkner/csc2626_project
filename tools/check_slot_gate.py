"""Check which cube slots pi_l's learned slot gate selects for each subgoal.

FiLMDiffusionNet (state_dim == 65) encodes the state only through two soft-selected
slots (src, dst) out of 4 cubes + a goal anchor, chosen by a softmax gate on the
subgoal embedding. If training settles on a gate that leaves out the cube a subgoal
names, pi_l cannot complete that subgoal and success collapses to ~0. On the
pilot (before the all-cube geometry input) this explained all 6 collapsed
checkpoints out of 172.

Usage:
  python tools/check_slot_gate.py CKPT [CKPT ...]
Prints, per subgoal, the argmax src/dst slot. Flags:
  !!  a pick subgoal whose cube is in neither slot (pi_l cannot find the cube;
      this is the failure that predicted collapse on stack/exec).
  ?   a place subgoal whose target (cube for stack, bin anchor for put) is in
      neither slot. Softer: once cubes are stacked, a cube below can stand in.
"""

from __future__ import annotations

import argparse
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from models import HierarchicalAgent, parse_subgoal  # noqa: E402


def required_slot(subgoal: str, slot_names: tuple[str, ...]) -> tuple[str | None, str]:
    """(slot the subgoal needs, severity): single-object -> src (hard); two-object -> dst or anchor."""
    _, src, dst, single_obj = parse_subgoal(subgoal)
    if src is None:
        return None, "  "
    if single_obj:
        return (src if src in slot_names else None), "!!"
    target = dst if (dst is not None and dst in slot_names) else "anchor"
    return target, "? "


def gate_report(
    path: str, subgoals: set[str] | None = None, device: str = "cpu"
) -> list[tuple[str, str, str, str]]:
    agent = HierarchicalAgent.load(path, text_mode="clip", device=device)
    net = agent.pi_l_ema
    if not getattr(net, "has_obj_slots", False):
        return []
    slots = list(agent.slot_names) + ["anchor"]
    n_slots = net.num_slots_total
    rows = []
    with torch.no_grad():
        for z in agent.vocab:
            if subgoals is not None and z not in subgoals:
                continue
            emb = agent.vocab_embs[agent.subgoal_to_idx[z]].unsqueeze(0).float()
            w = F.softmax(net.slot_gate(net._encode_subgoal(emb)).view(1, 2, n_slots), dim=-1)[0]
            src, dst = slots[int(w[0].argmax())], slots[int(w[1].argmax())]
            need, severity = required_slot(z, agent.slot_names)
            flag = "  " if need is None or need in (src, dst) else severity
            rows.append((z, src, dst, flag))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ckpts", nargs="+")
    p.add_argument("--only_bad", action="store_true", help="Print only flagged subgoals.")
    p.add_argument(
        "--demos",
        default=None,
        help="Only check subgoals that occur in this demo file's D_l (e.g. data/demos_stack_exec.pt).",
    )
    args = p.parse_args()
    subgoals = None
    if args.demos:
        raw = torch.load(args.demos, map_location="cpu", weights_only=True)
        vocab = list(raw["vocab"])
        subgoals = {vocab[i] for i in raw["dl_z_idxs"].unique().tolist()}
    for path in args.ckpts:
        rows = gate_report(path, subgoals)
        hard = sum(r[3] == "!!" for r in rows)
        soft = sum(r[3] == "? " for r in rows)
        print(f"== {path}: {hard} pick subgoal(s) miss their cube, {soft} place subgoal(s) miss their target")
        for z, src, dst, flag in rows:
            if flag == "  " and args.only_bad:
                continue
            print(f"   {flag} {z:22s} src={src:7s} dst={dst}")


if __name__ == "__main__":
    main()
