#!/bin/bash
#SBATCH --job-name=grpo-ehr
#SBATCH --output=/gscratch/scrubbed/parkmoll/logs/%j.out
#SBATCH --nodes=1
#SBATCH --gpus-per-node h200:2
#SBATCH --cpus-per-task=8
#SBATCH --time=8:00:00
#SBATCH --account kohlab
#SBATCH --partition gpu-h200

# Qwen3.5-4B GRPO with Miles against the Synthetic Hospital environment.
# Two containers on one node: the environment (HTTP, port 8081) and Miles (training, --nv).
#
# Usage (export the scorer token first; sbatch passes the environment through):
#   export EPIC_SIM_SCORER_TOKEN=...
#   sbatch slurm/run_miles.sh [extra args for run_qwen3_5_4b_sh.py]
#
# Stage beforehand from a login node (compute nodes have limited internet):
#   - $MILES_SIF       apptainer pull $MILES_SIF docker://radixark/miles:latest
#   - $MODEL_DIR/Qwen3.5-4B   hf download Qwen/Qwen3.5-4B --local-dir $MODEL_DIR/Qwen3.5-4B
# NOTE: /gscratch/scrubbed is purged after ~21 days of inactivity. Move MILES_SIF, the model
# and OUTPUT_DIR (checkpoints) to your lab's /gscratch space for anything you need to keep.

set -uo pipefail

# models have been symlinked from HF cache ($SCRATCH/hub/.cache) to $SCRATCH/miles/models for convenience
ROOT="/mmfs1/home/parkmoll/code/advocate-project"
SH_DIR="$ROOT/synthetic_hospital"
MILES_DIR="$ROOT/miles"
SCRATCH="/mmfs1/gscratch/scrubbed/parkmoll"
MILES_SIF="${MILES_SIF:-$SCRATCH/.apptainer/miles.sif}"
MODEL_DIR="${MODEL_DIR:-$SCRATCH/miles/models}"
OUTPUT_DIR="${OUTPUT_DIR:-$SCRATCH/miles/outputs}"
HF_CACHE="${HF_CACHE:-$SCRATCH/huggingface}"
ENV_PORT=8081
ENV_LOG="$SCRATCH/logs/${SLURM_JOB_ID:-local}-env.log"

# Size thread pools from the allocation, never from nproc.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export NUMEXPR_MAX_THREADS="$OMP_NUM_THREADS"
export EPIC_SIM_SCORER_TOKEN="-dev-scorer-token-change-in-production"

module load apptainer
mkdir -p "$OUTPUT_DIR" "$HF_CACHE" "$SH_DIR/sh-state" "$SH_DIR/logs" "$SH_DIR/results" "$(dirname "$ENV_LOG")"

for f in "$MILES_SIF" "$SH_DIR/synthetic_hospital.sif" "$MODEL_DIR/Qwen3.5-4B"; do
    [ -e "$f" ] || { echo "Missing: $f"; exit 1; }
done

# ---------------------------------------------------------------
# 1. Environment server (background), same pattern as slurm/run.sh
# ---------------------------------------------------------------
# Launched from the host (not nested): only the env server runs inside this container.
cd "$SH_DIR"
apptainer run \
    --env-file ".env" \
    --bind "$SH_DIR/sh-state:/var/lib/synthetic-hospital" \
    --bind "$SH_DIR/scripts:/app/scripts" \
    --bind "$SH_DIR/eval:/app/eval" \
    --bind "$SH_DIR/results:/app/results" \
    --bind "$SH_DIR/data:/app/data" \
    "$SH_DIR/synthetic_hospital.sif" \
    sh -c "entrypoint.sh load && exec uvicorn epic_sim.app.main:app --host 127.0.0.1 --port $ENV_PORT" \
    > "$ENV_LOG" 2>&1 &
ENV_PID=$!

cleanup() {
    echo "Stopping environment server (PID=$ENV_PID)"
    kill "$ENV_PID" 2>/dev/null
    wait "$ENV_PID" 2>/dev/null
}
trap cleanup EXIT

echo "Waiting for environment on port $ENV_PORT (log: $ENV_LOG)..."
for _ in $(seq 1 60); do
    curl -sf "http://localhost:${ENV_PORT}/docs" > /dev/null && break
    kill -0 "$ENV_PID" 2>/dev/null || { echo "Environment died:"; tail -n 50 "$ENV_LOG"; exit 1; }
    sleep 5
done
curl -sf "http://localhost:${ENV_PORT}/docs" > /dev/null || { echo "Environment never came up"; exit 1; }
echo "Environment is up."

# ---------------------------------------------------------------
# 2. Training in the Miles container
# ---------------------------------------------------------------
# EPIC_SIM_SCORER_TOKEN and thread vars are inherited from this shell (apptainer passes the
# host environment by default); the ray workers read them.
cd "$MILES_DIR"
echo "Initiating training in the Miles container..."
apptainer exec --nv \
    --bind "$MILES_DIR:/root/miles" \
    --bind "$MODEL_DIR:/root/models" \
    --bind "$SH_DIR/data:/root/datasets/synthetic_hospital" \
    --bind "$OUTPUT_DIR:/root/outputs" \
    --bind "$HF_CACHE:/root/.cache/huggingface" \
    "$MILES_SIF" \
    bash -lc "cd /root/miles && PYTHONPATH=/root/miles python examples/synthetic_hospital/run_qwen3_5_4b_sh.py \
        --env-url http://localhost:${ENV_PORT} \
        --num-gpus-per-node 2 \
        --data-dir /root/datasets \
        --model-dir /root/models \
        --output-dir /root/outputs \
        $*"
