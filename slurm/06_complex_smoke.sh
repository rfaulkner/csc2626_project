#!/bin/bash
#SBATCH --job-name=csc2626-complex-smoke
#SBATCH --account=aip-rgrosse
#SBATCH --output=slurm/output/%j_%x.out
#SBATCH --error=slurm/output/%j_%x.err
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

# Killarney smoke test for ext/complex-tasks (ClearAndStack-v0 & DrawerOrganize-v0):
#   1. Verifies state dims (65 / 107), snapshot roundtrip (incl. drawer qpos),
#      and closed-loop ScriptedPickPlaceExpert reliability across all 3 variants.
#   2. Runs a miniature end-to-end demo -> BC (v3 dynamic slots) -> IIL (lang/act/route) test.
#
# Submit: sbatch slurm/06_complex_smoke.sh

set -euo pipefail

readonly PROJECT_DIR="${PROJECT_DIR:-$(pwd)}"
cd "${PROJECT_DIR}"
mkdir -p slurm/output

export HF_HOME="${HF_HOME:-/scratch/${USER}/hf_cache}"
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

# shellcheck disable=SC1091
source .venv/bin/activate

python - <<'EOF'
import numpy as np
from envs import get_max_steps, make_env
from expert import ScriptedPickPlaceExpert

for task, expected_dim in (("clear_stack", 65), ("drawer", 107)):
    for variant in ("semantic", "exec", "mixed"):
        env = make_env(task, variant=variant)
        u = env.unwrapped
        expert = ScriptedPickPlaceExpert()
        obs, _ = env.reset(seed=0)
        assert obs.shape[-1] == expected_dim, f"{task}/{variant}: got dim {obs.shape[-1]}, expected {expected_dim}"

        # Snapshot roundtrip check (including cabinet articulation qpos).
        snap = u.save_snapshot()
        obs_a = obs[0].float().cpu().numpy()
        for _ in range(5):
            z_star, _ = u.oracle_subgoal()
            env.step(expert.act(env, z_star))
        u.load_snapshot(snap)
        obs_b = u.get_obs()[0].float().cpu().numpy()
        max_diff = float(np.max(np.abs(obs_a - obs_b)))
        assert max_diff < 1e-4, f"{task}/{variant}: snapshot mismatch max_diff={max_diff}"

        # Scripted expert reliability check over 10 episodes.
        wins, lens = 0, []
        max_steps = get_max_steps(env)
        for ep in range(10):
            obs, _ = env.reset(seed=100 + ep)
            expert.reset()
            for step in range(max_steps):
                z_star, _ = u.oracle_subgoal()
                obs, _, term, trunc, info = env.step(expert.act(env, z_star))
                if bool(info["success"][0].item()):
                    wins += 1
                    lens.append(step + 1)
                    break
                if bool(term[0]) or bool(trunc[0]):
                    break
        mean_len = float(np.mean(lens)) if lens else float("nan")
        print(f"[EXPERT] {task}/{variant}: {wins}/10 ({wins*10}%) mean_steps={mean_len:.1f} dim={obs.shape[-1]}")
        env.close()
EOF

SMOKE_ROOT="/scratch/${USER}/smoke_complex_${SLURM_JOB_ID:-local}"
mkdir -p "${SMOKE_ROOT}"
for task in clear_stack drawer; do
  demos="${SMOKE_ROOT}/demos_${task}_mixed.pt"
  bc="${SMOKE_ROOT}/bc_${task}_mixed"
  python collect_demos.py --task "${task}" --variant mixed --num_demos 6 --out "${demos}"
  python train_bc.py --task "${task}" --variant mixed --demos "${demos}" --out_dir "${bc}" \
    --steps_h 150 --steps_l 400 --calib_episodes 4 --eval_episodes 4 --text_mode hash
  python tools/check_slot_gate.py "${bc}/bc_ckpt.pt"
  for ch in lang act route; do
    python run_iil.py --task "${task}" --variant mixed --channel "${ch}" \
      --demos "${demos}" --bc_dir "${bc}" --out_dir "${SMOKE_ROOT}/res_${task}_${ch}" \
      --budget 15 --lam 0.1 --rounds 2 --episodes_per_round 3 --eval_episodes 4 \
      --steps_h 100 --steps_l 200 --cf_samples_per_round 2 --attr_cf_max 4 --text_mode hash
  done
done
echo "COMPLEX TASKS SMOKE TEST PASSED"
