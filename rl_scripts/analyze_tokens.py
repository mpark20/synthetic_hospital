
import json
import argparse
import math
from pathlib import Path
import pdb
import pandas as pd
from transformers import AutoTokenizer


def load_dataset(path):
    """Load either JSONL or JSON datasets."""
    path = Path(path)

    if path.suffix == ".jsonl":
        with path.open() as f:
            return [json.loads(line) for line in f if line.strip()]

    with path.open() as f:
        data = json.load(f)

    if isinstance(data, list):
        return data

    if isinstance(data, dict):
        if "data" in data:
            return data["data"]
        return [data]

    raise ValueError("Unsupported dataset format")


def normalize_messages(example):
    """
    Convert messages into the standard Transformers
    chat-template representation.

    Preserve tool calls and map tool_call_id to tool name.
    """
    messages = example["messages"]

    # Map tool call IDs to function names.
    tool_names = {}

    for msg in messages:
        if msg.get("role") == "assistant":
            for call in msg.get("tool_calls", []):
                tool_names[call["id"]] = (
                    call.get("function", {}).get("name", "")
                )

    normalized = []

    for msg in messages:
        role = msg["role"]

        item = {
            "role": role,
            "content": msg.get("content") or "",
        }

        if role == "assistant":
            if msg.get("tool_calls"):
                item["tool_calls"] = msg["tool_calls"]

            if msg.get("reasoning_content"):
                item["reasoning_content"] = msg["reasoning_content"]

        elif role == "tool":
            call_id = msg.get("tool_call_id")
            if call_id in tool_names:
                item["name"] = tool_names[call_id]

        normalized.append(item)

    return normalized


def count_example_tokens(tokenizer, example):
    """
    Count tokens after applying the model's chat template.

    Includes tool definitions, if present.
    """
    messages = normalize_messages(example)
    tools = example.get("tools")

    kwargs = {
        "tokenize": True,
        "add_generation_prompt": False,
    }

    if tools:
        kwargs["tools"] = tools

    token_ids = tokenizer.apply_chat_template(
        messages,
        **kwargs,
    )

    return len(token_ids["input_ids"])


def analyze_dataset(
    dataset_path,
    model_path,
    candidate_cutoffs=(2048, 4096, 8192, 12288, 16384, 24576, 32768),
):
    print(f"Loading tokenizer: {model_path}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
    )

    dataset = load_dataset(dataset_path)

    print(f"Loaded {len(dataset)} examples.")
    print("Counting tokens...")

    results = []

    for i, example in enumerate(dataset):
        try:
            n_tokens = count_example_tokens(tokenizer, example)

            results.append({
                "example_id": i,
                "tokens": n_tokens,
            })

        except Exception as e:
            print(f"\nERROR on example {i}: {e}")
            raise

        if (i + 1) % 10 == 0 or i + 1 == len(dataset):
            print(f"Processed {i + 1}/{len(dataset)}")

    df = pd.DataFrame(results)
    lengths = df["tokens"]

    # Summary statistics.
    print("\n" + "=" * 60)
    print("TOKEN LENGTH STATISTICS")
    print("=" * 60)

    stats = lengths.describe(
        percentiles=[0.50, 0.90, 0.95, 0.99]
    )

    print(stats.to_string())

    # Candidate cutoff analysis.
    print("\n" + "=" * 60)
    print("TRUNCATION ANALYSIS")
    print("=" * 60)

    print(
        f"{'Cutoff':>10} "
        f"{'Truncated':>12} "
        f"{'% Truncated':>14} "
        f"{'Max retained':>14}"
    )

    for cutoff in candidate_cutoffs:
        truncated = int((lengths > cutoff).sum())
        pct = 100 * truncated / len(lengths)

        print(
            f"{cutoff:>10,} "
            f"{truncated:>12} "
            f"{pct:>13.1f}% "
            f"{min(lengths.max(), cutoff):>14,}"
        )

    # Recommended cutoff: round P99 upward to nearest 1024.
    p99 = float(lengths.quantile(0.99))
    recommendation = math.ceil(p99 / 1024) * 1024

    print("\n" + "=" * 60)
    print("RECOMMENDATION")
    print("=" * 60)

    print(f"P95: {lengths.quantile(0.95):,.0f} tokens")
    print(f"P99: {p99:,.0f} tokens")
    print(f"Maximum: {lengths.max():,} tokens")
    print(f"Suggested cutoff (P99 rounded up): {recommendation:,}")

    # # Save per-example results.
    # df.to_csv("token_lengths.csv", index=False)

    # # Histogram.
    # plt.figure(figsize=(10, 5))
    # plt.hist(lengths, bins=30, edgecolor="black")
    # plt.axvline(
    #     recommendation,
    #     linestyle="--",
    #     label=f"Suggested cutoff: {recommendation}",
    # )
    # plt.xlabel("Token length")
    # plt.ylabel("Number of examples")
    # plt.title("Training Dataset Token Length Distribution")
    # plt.legend()
    # plt.tight_layout()
    # plt.savefig("token_length_distribution.png", dpi=150)

    # print("\nSaved:")
    # print("  token_lengths.csv")
    # print("  token_length_distribution.png")

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        required=True,
        help="Path to JSON or JSONL dataset",
    )

    parser.add_argument(
        "--model",
        required=True,
        help="Local model directory or Hugging Face model ID",
    )

    args = parser.parse_args()

    analyze_dataset(
        dataset_path=args.dataset,
        model_path=args.model,
    )
