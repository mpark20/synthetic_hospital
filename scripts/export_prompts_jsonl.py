"""Export a task/split of SyntheticHospitalEnv as a JSONL file of prompts.

One record per dataset entry:

    {"gt_id": 123, "patient_id": 45,
     "prompt": [{"role": "system", "content": ...}, {"role": "user", "content": ...}],
     "ground_truth": {...}}

`prompt` is OpenAI chat-completions compatible: the env's instructions are the system
message and its intro is the first user message (same as scripts/env_run.py).
`ground_truth` is the oracle answer from the scorer-only /env/oracle endpoint (as in
rl_scripts/reward_probes.py), i.e. the arguments of the task's submit tool; for
patient_diagnosis that is {"active_diagnoses": [...], "chronic_conditions": [...]}.

    python scripts/export_prompts_jsonl.py --task patient_diagnosis --split train \
        --out data/sh_patient_diagnosis_train.jsonl --base-url http://localhost:8081
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.env_client import SyntheticHospitalEnv  # noqa: E402

TASKS = ["patient_diagnosis", "context_summarization", "evidence_retrieval", "imaging_indication"]


def split_instances(env: SyntheticHospitalEnv, task: str, split: str, page: int = 500) -> list[dict]:
    """All instances of a task/split, via the scorer's paged listing."""
    items: list[dict] = []
    while True:
        chunk = env.instances(task, split, limit=page, offset=len(items))
        items.extend(chunk)
        if len(chunk) < page:
            return items


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, choices=["public", "heldout", "train"])
    ap.add_argument("--task", default="patient_diagnosis", choices=TASKS)
    ap.add_argument("--out", required=True, help="output .jsonl path (overwritten)")
    ap.add_argument("--base-url", default=os.environ.get("SH_BASE_URL", "http://localhost:8000"))
    ap.add_argument("--token", default=os.environ.get("EPIC_SIM_SCORER_TOKEN", "dev-scorer-token-change-in-production"))
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    with SyntheticHospitalEnv(args.base_url, scorer_token=args.token) as env:
        items = split_instances(env, args.task, args.split)
        print(f"{len(items)} instances for task={args.task} split={args.split}", flush=True)
        with open(tmp_path, "w") as f:
            for n, it in enumerate(items, start=1):
                obs = env.reset(gt_id=it["gt_id"])
                try:
                    # Scorer-only endpoint: the label-derived answer, in the submit tool's argument format.
                    r = env._client.get(f"/env/oracle/{env.episode_id}")
                    r.raise_for_status()
                    ground_truth = r.json()["arguments"]
                finally:
                    env.close()  # only the prompt and oracle are needed; don't leave the episode open
                record = {
                    "gt_id": obs.gt_id,
                    "patient_id": obs.patient_id,
                    "prompt": [
                        {"role": "system", "content": obs.instructions},
                        {"role": "user", "content": obs.intro},
                    ],
                    "ground_truth": ground_truth,
                }
                f.write(json.dumps(record) + "\n")
                if n % 100 == 0:
                    print(f"  {n}/{len(items)}", flush=True)

    os.replace(tmp_path, out_path)  # only publish a complete file
    print(f"wrote {len(items)} records to {out_path}")


if __name__ == "__main__":
    main()
