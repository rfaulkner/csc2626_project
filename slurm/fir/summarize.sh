#!/bin/bash
#SBATCH --job-name=csc2626-plot
#SBATCH --account=def-zhijing
#SBATCH --output=/scratch/%u/csc2626/logs/%x_%j.out
#SBATCH --error=/scratch/%u/csc2626/logs/%x_%j.err
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

# Aggregate RESULTS_ROOT into SUMMARY_DIR (default ${WORK}/summary_yj). Submit: sbatch slurm/fir/summarize.sh

source slurm/fir/common.sh
python plot_results.py --results_dir "${RESULTS_ROOT}" --out_dir "${SUMMARY_DIR:-${WORK}/summary_yj}"
