"""Miles agent function + reward hook for SyntheticHospitalEnv.

Plugs into Miles' agentic (TITO) rollout:

    --custom-generate-function-path miles.rollout.generate_hub.agentic_tool_call.generate
    --custom-agent-function-path    training.sh_agent.run
    --custom-rm-path                training.sh_agent.custom_rm
    --use-session-server --tito-model <family> --hf-checkpoint <model>

Each dataset row needs `metadata = {"gt_id": <int>}` (see `env.instances()`); `prompt` is
ignored in favour of the env's own system prompt / intro / tools, so a placeholder messages
list is fine. Using gt_id (not a seed) keeps every sample in a GRPO group on the same instance.

Env config comes from the same variables as scripts/env_run.py:
SH_BASE_URL, EPIC_SIM_SCORER_TOKEN. The policy never sees the scorer token.

Run directly to smoke-test against any OpenAI-compatible server (e.g. vLLM/SGLang):

    python -m training.sh_agent --base-url http://localhost:30000 --gt-id 123
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.env_client import SyntheticHospitalEnv  # noqa: E402

SH_BASE_URL = os.environ.get("SH_BASE_URL", "http://localhost:8000")
SCORER_TOKEN = os.environ.get("EPIC_SIM_SCORER_TOKEN", "dev-scorer-token-change-in-production")
EXTRA_TURNS = 5          # server enforces the budget; extra turns let a model that ignores the warning still submit
CHAT_TIMEOUT = 600.0


async def run(base_url: str, prompt: Any, request_kwargs: dict, metadata: dict, **kwargs) -> dict | None:
    """One episode. Sends every chat turn to {base_url}/v1/chat/completions (Miles' session
    server records tokens/logprobs) and returns the env reward, which Miles merges into
    sample.metadata."""
    env = SyntheticHospitalEnv(SH_BASE_URL, scorer_token=SCORER_TOKEN)
    result: dict[str, Any] = {"reward": 0.0, "done": False, "steps": 0}
    try:
        obs = await asyncio.to_thread(env.reset, gt_id=int(metadata["gt_id"]))
        result.update(gt_id=obs.gt_id, task=obs.task)
        messages: list[dict] = [{"role": "system", "content": obs.instructions},
                                {"role": "user", "content": obs.intro}]
        done = False
        async with httpx.AsyncClient(timeout=CHAT_TIMEOUT) as http:
            for _ in range(obs.budget + EXTRA_TURNS):
                r = await http.post(f"{base_url}/v1/chat/completions", json={
                    "model": "default", "messages": messages, "tools": obs.tools, **request_kwargs})
                if r.status_code >= 400:     # typically context overflow: end the episode at reward 0
                    result["error"] = f"chat {r.status_code}: {r.text[:300]}"
                    break
                choice = r.json()["choices"][0]
                msg = choice["message"]
                messages.append(msg)         # full history, verbatim, so the session matcher sees a pure append
                if choice.get("finish_reason") == "length":
                    result["error"] = "truncated"
                    break

                tool_calls = msg.get("tool_calls")
                if not tool_calls:
                    messages.append({"role": "user", "content":
                                     f"Please call a tool or submit your answer with {obs.submit_tool}."})
                    continue

                for tc in tool_calls:
                    fn = tc["function"]
                    try:
                        args = json.loads(fn.get("arguments") or "{}")
                        if not isinstance(args, dict):
                            raise ValueError("arguments must be a JSON object")
                    except ValueError as e:
                        messages.append({"role": "tool", "tool_call_id": tc["id"],
                                         "content": f"error: invalid tool arguments: {e}"})
                        continue
                    try:
                        _, reward, done, info = await asyncio.to_thread(env.step, fn["name"], args)
                        text = info["observation_text"]
                        result.update(reward=reward, steps=info["step"], metric=info.get("reward_metric"),
                                      metrics=info.get("metrics"))
                    except RuntimeError as e:    # e.g. episode already ended server-side
                        text, done = f"error: {e}", True
                    messages.append({"role": "tool", "tool_call_id": tc["id"], "content": text})
                    if done:
                        break
                if done:
                    break
        result["done"] = done
    except Exception as e:  # env/network failure: score 0 rather than crash the rollout worker
        result["error"] = repr(e)
    finally:
        try:
            await asyncio.to_thread(env.close)       # abandons the episode server-side if unfinished
        finally:
            env._client.close()
    return result


async def custom_rm(args, sample) -> float:
    """Terminal env reward in [0, 1]; 0 if the episode failed or never submitted."""
    return float((sample.metadata or {}).get("reward", 0.0))


async def abort(args) -> None:
    """Optional Miles hook (oversampling abort). Episodes are closed in run()'s finally block,
    so there is nothing external to stop."""


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", required=True, help="OpenAI-compatible server root (no /v1)")
    ap.add_argument("--gt-id", type=int, required=True)
    ap.add_argument("--max-tokens", type=int, default=4096)
    a = ap.parse_args()
    out = asyncio.run(run(a.base_url.rstrip("/"), None, {"max_tokens": a.max_tokens, "temperature": 1.0},
                          {"gt_id": a.gt_id}))
    print(json.dumps(out, indent=2, default=str))
