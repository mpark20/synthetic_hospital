#!/bin/bash
#SBATCH --job-name=grpo-ehr
#SBATCH --output=/gscratch/scrubbed/parkmoll/logs/%j.out
#SBATCH --nodes=1
#SBATCH --gpus-per-node h200:2
#SBATCH --mem 160G
#SBATCH --cpus-per-task=8
#SBATCH --time=8:00:00
#SBATCH --account kohlab
#SBATCH --partition gpu-h200

# Qwen3.5-4B GRPO with Miles against the Synthetic Hospital environment.
# Two containers on one node: the environment (HTTP, port 8081) and Miles (training, --nv).
#
# Usage
#   sbatch slurm/run_miles.sh [extra args for run_qwen3_5_4b_sh.py]
#
# Stage beforehand from a login node (compute nodes have limited internet):
#   - $MILES_SIF       apptainer pull $MILES_SIF docker://radixark/miles:latest
#   - $MILES_TMPDIR/models/Qwen3.5-4B   hf download Qwen/Qwen3.5-4B --local-dir $MILES_TMPDIR/models/Qwen3.5-4B
# NOTE: /gscratch/scrubbed is purged after ~21 days of inactivity. Move MILES_SIF, the model
# and $MILES_TMPDIR/outputs (checkpoints) to your lab's /gscratch space for anything you need to keep.

set -uo pipefail

# models have been symlinked from HF cache ($SCRATCH/hub/.cache) to $SCRATCH/miles/models for convenience
ROOT="/mmfs1/home/parkmoll/code/advocate-project"
SH_DIR="$ROOT/synthetic_hospital"
MILES_DIR="$ROOT/miles"

SCRATCH="/mmfs1/gscratch/scrubbed/parkmoll"
MILES_TMPDIR="$SCRATCH/miles"
MILES_SIF="$SCRATCH/.apptainer/miles.sif"
HF_CACHE="${HF_CACHE:-$SCRATCH/huggingface}"

ENV_PORT=8081
ENV_LOG="$SCRATCH/logs/${SLURM_JOB_ID:-local}-env.log"
TRAIN_LOG="$SCRATCH/logs/${SLURM_JOB_ID:-local}-train.log"


# Size thread pools from the allocation, never from nproc.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export NUMEXPR_MAX_THREADS="$OMP_NUM_THREADS"
export no_proxy="localhost,127.0.0.1"
export NCCL_DEBUG=INFO
export NCCL_NVLS_ENABLE=0

export PGPORT=5433
export SH_REDIS_PORT=6378
export EPIC_SIM_SCORER_TOKEN="dev-scorer-token-change-in-production"

module load apptainer
module load cuda
module load gcc

mkdir -p "$$MILES_TMPDIR/outputs" "$HF_CACHE" "$SH_DIR/sh-state" "$SH_DIR/logs" "$SH_DIR/results" "$(dirname "$ENV_LOG")"

for f in "$MILES_SIF" "$SH_DIR/synthetic_hospital.sif" "$MILES_TMPDIR/models/Qwen3.5-4B"; do
    [ -e "$f" ] || { echo "Missing: $f"; exit 1; }
done

# ---------------------------------------------------------------
# 1. Environment server (background), same pattern as slurm/run.sh
# ---------------------------------------------------------------
# Launched from the host (not nested): only the env server runs inside this container.
PG_HOSTPORT="127.0.0.1:$PGPORT/epic_sim"

cd "$SH_DIR"
apptainer run \
    --env "PGPORT=$PGPORT" \
    --env "SH_REDIS_PORT=$SH_REDIS_PORT" \
    --env "EPIC_SIM_DATABASE_URL=postgresql+asyncpg://epic_sim:dev_password@$PG_HOSTPORT" \
    --env "EPIC_SIM_DATABASE_URL_SYNC=postgresql+psycopg://epic_sim:dev_password@$PG_HOSTPORT" \
    --env "DATABASE_URL=postgresql://epic_sim:dev_password@$PG_HOSTPORT" \
    --env "EPIC_SIM_REDIS_URL=redis://127.0.0.1:$SH_REDIS_PORT/0" \
    --env "SH_BASE_URL=http://127.0.0.1:${ENV_PORT}" \
    --bind "$SH_DIR/sh-state:/var/lib/synthetic-hospital" \
    --bind "$SH_DIR/epic_sim:/app/epic_sim" \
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
trap cleanup EXIT TERM INT

echo "Waiting for environment on port $ENV_PORT (log: $ENV_LOG)..."
for _ in $(seq 1 60); do
    curl -sf "http://127.0.0.1:${ENV_PORT}/docs" > /dev/null && break
    kill -0 "$ENV_PID" 2>/dev/null || { echo "Environment died:"; tail -n 50 "$ENV_LOG"; exit 1; }
    sleep 5
done
curl -sf "http://127.0.0.1:${ENV_PORT}/docs" > /dev/null || { echo "Environment never came up"; exit 1; }
echo "Environment is up."

# ---------------------------------------------------------------
# 2. Training in the Miles container
# ---------------------------------------------------------------
# EPIC_SIM_SCORER_TOKEN and thread vars are inherited from this shell (apptainer passes the
# host environment by default); the ray workers read them.
cd "$MILES_DIR"
echo "Initiating training in the Miles container (log: $TRAIN_LOG)..."
apptainer exec --nv --pid \
    --env-file ".env" \
    --bind "$MILES_DIR:/root/miles" \
    --bind "$MILES_TMPDIR/models:/root/models" \
    --bind "$MILES_TMPDIR/outputs:/root/outputs" \
    --bind "$SH_DIR/data:/root/datasets/synthetic_hospital" \
    --bind "$HF_CACHE:/root/.cache/huggingface" \
    "$MILES_SIF" \
    bash -lc "\
        trap 'ray stop --force >/dev/null 2>&1; pkill -9 -f \"[s]glang\"; pkill -9 -f \"[r]ay::\"' EXIT
        cd /root/miles && PYTHONPATH=/root/miles python examples/synthetic_hospital/run_qwen3_5_4b_sh.py \
            --run-id "261105-052014-37ex" \
            --env-url http://127.0.0.1:${ENV_PORT} \
            --num-gpus-per-node 2 \
            --data-dir /root/datasets \
            --model-dir /root/models \
            --output-dir /root/outputs \
    " > "$TRAIN_LOG" 2>&1
TRAIN_RC=$?
echo "Training exited with code $TRAIN_RC"
exit "$TRAIN_RC"
