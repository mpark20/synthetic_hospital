#!/bin/bash
#SBATCH --job-name=qwen-ehr
#SBATCH --output=/gscratch/scrubbed/parkmoll/logs/%A_%a.out
#SBATCH --array=0-7
#SBATCH --nodes=1
#SBATCH --gpus-per-node=l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --account kohlab
#SBATCH --partition gpu-l40s

# Sharded reward_variance: array task I of N runs instances I, I+N, ... with its own vLLM (1 GPU),
# env server, state dir and output file. Tasks may share a node, so ports and paths are per-task.
#
#   sbatch slurm/rollouts_array.sh              # 8 shards
#   sbatch --array=0-7%4 slurm/rollouts_array.sh   # same, at most 4 running at once
#   (N is taken from the array size, so changing --array changes the sharding; keep it consistent
#    across reruns, or the shard files will overlap)
#
# A rerun or requeue resumes: finished (gt_id, sample) pairs in the shard's file are skipped.
# When all tasks finish:
#   cat results/reward_variance_qwen3-4b.shard*.jsonl > results/reward_variance_qwen3-4b.jsonl
#   python rl_scripts/reward_variance.py --analyze-only results/reward_variance_qwen3-4b.jsonl \
#       --exclude data/rl_exclude.json

# Local (vLLM) vs API models:
#   default (USE_VLLM=1): serve VLLM_MODEL with vLLM on this task's GPU, as above.
#   API model (USE_VLLM=0): skip vLLM entirely; the model/endpoint/key come from eval/config.py's
#   MODEL_REGISTRY (key from ANTHROPIC_API_KEY etc. in .env). No GPU is needed, so override the
#   GPU-oriented #SBATCH defaults on the command line, e.g.:
#     USE_VLLM=0 SH_MODEL_TAG=sonnet-5.5 sbatch --gpus-per-node=0 --mem=16G --time=12:00:00 \
#         --partition=<cpu partition> slurm/rollouts_array.sh
#   (check `sacctmgr show assoc where user=$USER format=Account%20,Partition` for a valid partition).
#   Each task runs $WORKERS concurrent requests (default 4) against the API, so total concurrency is
#   WORKERS x array size; lower WORKERS (e.g. WORKERS=4) if you hit rate limits.

set -uo pipefail

USE_VLLM="${USE_VLLM:-1}"
export SH_MODEL_TAG="${SH_MODEL_TAG:-qwen3.5-4b}"
VLLM_MODEL="${VLLM_MODEL:-Qwen/Qwen3.5-4B}"

PROJECT_DIR="/mmfs1/home/parkmoll/code/advocate-project/synthetic_hospital"
TASK_ID="${SLURM_ARRAY_TASK_ID:?submit with sbatch --array}"
NUM_TASKS="${SLURM_ARRAY_TASK_COUNT:?submit with sbatch --array}"
LOG_DIR="/gscratch/scrubbed/parkmoll/logs"

VLLM_PORT=$((30100 + TASK_ID))
API_PORT=$((8100 + TASK_ID))
VLLM_LOG="$LOG_DIR/vllm-${SLURM_ARRAY_JOB_ID}-${TASK_ID}.log"
SPLIT="heldout"
OUT="results/rollouts/${SH_MODEL_TAG}/reward_variance_${SH_MODEL_TAG}_${SPLIT}.shard${TASK_ID}of${NUM_TASKS}.jsonl"
# ---------------------------------------------------------------
# Serve the model on this task's GPU (vLLM mode only)
# ---------------------------------------------------------------

MODEL_URL_ARG=""
if [ "$USE_VLLM" = "1" ]; then
    source /gscratch/scrubbed/parkmoll/virtual_envs/vllm_env/bin/activate
    module load gcc
    module load cuda/13.4.2

    echo "Starting vLLM on port $VLLM_PORT (model: $VLLM_MODEL, log: $VLLM_LOG)"
    vllm serve "$VLLM_MODEL" \
        --port "$VLLM_PORT" \
        --max-model-len 65536 \
        --tensor-parallel-size 1 \
        --enable-auto-tool-choice \
        --tool-call-parser qwen3_coder \
        > "$VLLM_LOG" 2>&1 &
    VLLM_PID=$!

    cleanup() {
        echo "Shutting down vLLM (PID=$VLLM_PID)"
        kill "$VLLM_PID" 2>/dev/null
        wait "$VLLM_PID" 2>/dev/null
    }
    trap cleanup EXIT

    echo "Waiting for vLLM to be ready (VLLM_PID=$VLLM_PID)"
    until curl -sf "http://localhost:${VLLM_PORT}/health" > /dev/null; do
        if ! kill -0 "$VLLM_PID" 2>/dev/null; then
            echo "vLLM died during startup. Last log lines:"
            tail -n 50 "$VLLM_LOG"
            exit 1
        fi
        sleep 5
    done
    echo "vLLM is ready."
    MODEL_URL_ARG="--model-url http://localhost:$VLLM_PORT/v1"
else
    echo "USE_VLLM=0: skipping vLLM, using API model '$SH_MODEL_TAG' from the model registry"
fi

# ---------------------------------------------------------------
# Enter the apptainer, start this task's API, then run its shard
# ---------------------------------------------------------------

cd "$PROJECT_DIR" || exit 1
STATE_DIR="$PWD/sh-state-${TASK_ID}"
mkdir -p logs results "$STATE_DIR"
module load apptainer

# Apptainer shares the host network (and /tmp), so every task on a node would otherwise fight over the
# container's fixed Postgres :5432, Redis :6379 and socket dir; allinone.sh reads these three.
export PGPORT=$((5500 + TASK_ID))
export SH_REDIS_PORT=$((6400 + TASK_ID))
export SH_SOCKET_DIR="/tmp/synthetic-hospital-${SLURM_ARRAY_JOB_ID}-${TASK_ID}"

# The image bakes in connection URLs on :5432/:6379 (Dockerfile ENV), so allinone.sh's
# `${VAR:-default}` never uses the per-task ports above; set the URLs explicitly (--env wins).
PG_HOSTPORT="127.0.0.1:${PGPORT}/epic_sim"

# NOTE: add back --temperature 1.0 for rollout sampling
apptainer run \
    --env-file "$PWD/.env" \
    --env "PGPORT=$PGPORT" \
    --env "SH_REDIS_PORT=$SH_REDIS_PORT" \
    --env "SH_SOCKET_DIR=$SH_SOCKET_DIR" \
    --env "EPIC_SIM_DATABASE_URL=postgresql+asyncpg://epic_sim:dev_password@$PG_HOSTPORT" \
    --env "EPIC_SIM_DATABASE_URL_SYNC=postgresql+psycopg://epic_sim:dev_password@$PG_HOSTPORT" \
    --env "DATABASE_URL=postgresql://epic_sim:dev_password@$PG_HOSTPORT" \
    --env "EPIC_SIM_REDIS_URL=redis://127.0.0.1:${SH_REDIS_PORT}/0" \
    --bind "$STATE_DIR:/var/lib/synthetic-hospital" \
    --bind "$PWD/scripts:/app/scripts" \
    --bind "$PWD/rl_scripts:/app/rl_scripts" \
    --bind "$PWD/eval:/app/eval" \
    --bind "$PWD/results:/app/results" \
    --bind "$PWD/data:/app/data" \
    synthetic_hospital.sif \
    sh -c "
        echo 'Entering apptainer container...'
        entrypoint.sh load

        echo 'Starting server on port $API_PORT'
        uvicorn epic_sim.app.main:app --host 127.0.0.1 --port $API_PORT --timeout-keep-alive 300 > \$SH_STATE_DIR/api.log 2>&1 &
        APP_PID=\$!
        trap 'kill \$APP_PID 2>/dev/null' EXIT

        sleep 5
        echo \"App is up (PID=\$APP_PID).\"
        echo 'Running shard $TASK_ID/$NUM_TASKS'

        python rl_scripts/reward_variance.py \
            --model $SH_MODEL_TAG \
            $MODEL_URL_ARG \
            --split $SPLIT \
            --samples 3 \
            --workers ${WORKERS:-4} \
            --shard $TASK_ID/$NUM_TASKS \
            --base-url http://localhost:$API_PORT \
            --exclude data/rl_exclude.json \
            --out $OUT
    "
