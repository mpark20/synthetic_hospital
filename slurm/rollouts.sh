
#!/bin/bash

#SBATCH --job-name=qwen-ehr
#SBATCH --output=/gscratch/scrubbed/parkmoll/logs/%j.out
#SBATCH --nodes=1
#SBATCH --gpus-per-node=l40s:2
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --account kohlab
#SBATCH --partition gpu-l40s

PROJECT_DIR="/mmfs1/home/parkmoll/code/advocate-project/synthetic_hospital"
VLLM_PORT=30001
VLLM_LOG="/gscratch/scrubbed/parkmoll/logs/vllm-server.log"
VLLM_MODEL="/gscratch/scrubbed/parkmoll/llama_factory/qwen3.5-4b/full/sft"
VLLM_STARTUP_TIMEOUT=600

export SH_MODEL_TAG="qwen3.5-9b"
export API_PORT=8001

# ---------------------------------------------------------------
# Check whether vLLM is already running; start if necessary
# ---------------------------------------------------------------

VLLM_URL="http://localhost:${VLLM_PORT}/health"

if curl -sf "$VLLM_URL" > /dev/null; then
    echo "vLLM is already running on port $VLLM_PORT. Skipping startup."
else
    echo "Starting vLLM on port $VLLM_PORT (model: $VLLM_MODEL, log: $VLLM_LOG)"
    source /gscratch/scrubbed/parkmoll/virtual_envs/vllm_env/bin/activate
    module load gcc
    module load cuda/13.4.2

    vllm serve "$VLLM_MODEL" \
        --port "$VLLM_PORT" \
        --max-model-len 65536 \
        --tensor-parallel-size 2 \
        --enable-auto-tool-choice \
        --tool-call-parser qwen3_coder \
        > "$VLLM_LOG" 2>&1 &

    VLLM_PID=$!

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
fi

# ---------------------------------------------------------------
# Enter the apptainer, start the API, then run the agent
# ---------------------------------------------------------------

cd "$PROJECT_DIR" || exit 1
mkdir -p logs results/traces "$PWD/sh-state"
module load apptainer

apptainer run \
    --env-file "$PWD/.env" \
    --bind "$PWD/sh-state:/var/lib/synthetic-hospital" \
    --bind "$PWD/scripts:/app/scripts" \
    --bind "$PWD/rl_scripts:/app/rl_scripts" \
    --bind "$PWD/eval:/app/eval" \
    --bind "$PWD/results:/app/results" \
    --bind "$PWD/data:/app/data" \
    synthetic_hospital.sif \
    sh -c '
        echo "Entering apptainer container..."
        entrypoint.sh load

        echo "Starting server"
        uvicorn epic_sim.app.main:app --host 127.0.0.1 --port $SH_APP_PORT > $SH_STATE_DIR/api.log 2>&1 &

        APP_PID=$!
        trap "kill $APP_PID 2>/dev/null" EXIT

        sleep 5
        echo "App is up (PID=$APP_PID)."
        echo "Running agent eval (model: $SH_MODEL_TAG)"

        python rl_scripts/reward_variance.py \
            --model $SH_MODEL_TAG \
            --split heldout \
            --samples 8 \
            --temperature 1.0 \
            --workers 4 \
            --base-url http://localhost:$SH_APP_PORT \
            --exclude data/rl_exclude.json \
            --out results/reward_variance_{$SH_MODEL_TAG}.jsonl
    '
