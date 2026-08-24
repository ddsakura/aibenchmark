#!/usr/bin/env python3
"""Local LLM benchmark runner for Ollama, LM Studio, and oMLX.

The script intentionally uses only the Python standard library so it can run on
fresh macOS installs without a dependency step.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_CONFIG = {
    "prompts": [
        {
            "name": "short_qa",
            "prompt": "用繁體中文用三點說明：為什麼本地 LLM benchmark 要分開量測 prompt processing 與 token generation？",
            "max_tokens": 160,
        },
        {
            "name": "reasoning",
            "prompt": "A train leaves Taipei at 80 km/h. Another leaves Kaohsiung at 70 km/h. The cities are 350 km apart. Explain step by step when they meet.",
            "max_tokens": 220,
        },
        {
            "name": "coding",
            "prompt": "Write a Python function that returns the top 5 most frequent words in a string. Include a tiny example.",
            "max_tokens": 260,
        },
        {
            "name": "long_context",
            "prompt": "Summarize the following policy into 5 bullets, then list 3 risks. Policy: "
            + ("Employees may use local AI tools for confidential work only when models run fully on device, logs are disabled, "
               "and generated outputs are reviewed before use. " * 80),
            "max_tokens": 240,
        },
    ]
}


@dataclass(frozen=True)
class RunSpec:
    provider: str
    model: str
    base_url: str
    temperature: float
    seed: int | None
    api_key: str | None


def auth_headers(api_key: str | None = None) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def post_json(url: str, payload: dict[str, Any], timeout: int, api_key: str | None = None) -> urllib.response.addinfourl:
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers=auth_headers(api_key),
        method="POST",
    )
    return urllib.request.urlopen(request, timeout=timeout)


def approx_token_count(text: str) -> int:
    # A portable approximation for providers that do not report token counts.
    # For English this is roughly chars/4; for CJK, each non-space char is a
    # better lower-bound than whitespace splitting.
    if not text:
        return 0
    non_space = sum(1 for char in text if not char.isspace())
    return max(1, round(non_space / 3.8))


def stream_json_lines(response: urllib.response.addinfourl):
    for raw_line in response:
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        if line.startswith("data: "):
            line = line[6:]
        if line == "[DONE]":
            break
        yield json.loads(line)


def fmt_seconds(value: Any) -> str:
    return f"{value:.3f}s" if isinstance(value, (int, float)) else "n/a"


def fmt_tok_s(value: Any) -> str:
    return f"{value:.1f} tok/s" if isinstance(value, (int, float)) else "n/a"


def run_ollama(spec: RunSpec, prompt: str, max_tokens: int, timeout: int) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": spec.model,
        "prompt": prompt,
        "stream": True,
        "options": {
            "temperature": spec.temperature,
            "num_predict": max_tokens,
        },
    }
    if spec.seed is not None:
        payload["options"]["seed"] = spec.seed

    start = time.perf_counter()
    first_token_at: float | None = None
    output = []
    final: dict[str, Any] = {}

    with post_json(f"{spec.base_url.rstrip('/')}/api/generate", payload, timeout, spec.api_key) as response:
        for event in stream_json_lines(response):
            piece = event.get("response", "") or event.get("thinking", "")
            if piece and first_token_at is None:
                first_token_at = time.perf_counter()
            output.append(piece)
            if event.get("done"):
                final = event

    end = time.perf_counter()
    text = "".join(output)
    eval_count = final.get("eval_count") or approx_token_count(text)
    prompt_eval_count = final.get("prompt_eval_count")
    eval_duration_ns = final.get("eval_duration")
    prompt_eval_duration_ns = final.get("prompt_eval_duration")

    return {
        "ttft_s": (first_token_at - start) if first_token_at else None,
        "total_s": end - start,
        "output_chars": len(text),
        "output_tokens": eval_count,
        "output_tok_s": (eval_count / (eval_duration_ns / 1_000_000_000)) if eval_duration_ns else None,
        "wall_output_tok_s": eval_count / max(end - (first_token_at or start), 1e-9) if eval_count else None,
        "prompt_tokens": prompt_eval_count,
        "prompt_tok_s": (prompt_eval_count / (prompt_eval_duration_ns / 1_000_000_000))
        if prompt_eval_count and prompt_eval_duration_ns
        else None,
        "load_s": (final.get("load_duration") / 1_000_000_000) if final.get("load_duration") else None,
        "raw_provider_metrics": final,
    }


def openai_delta_text(delta: dict[str, Any]) -> str:
    return "".join(
        value
        for key in ["content", "reasoning_content", "reasoning", "thinking"]
        if isinstance((value := delta.get(key)), str) and value
    )


def run_openai_compatible(spec: RunSpec, prompt: str, max_tokens: int, timeout: int) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": spec.model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": spec.temperature,
        "max_tokens": max_tokens,
        "stream": True,
    }
    if spec.seed is not None:
        payload["seed"] = spec.seed

    start = time.perf_counter()
    first_token_at: float | None = None
    output = []

    with post_json(f"{spec.base_url.rstrip('/')}/v1/chat/completions", payload, timeout, spec.api_key) as response:
        for event in stream_json_lines(response):
            choices = event.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            piece = openai_delta_text(delta)
            if piece and first_token_at is None:
                first_token_at = time.perf_counter()
            output.append(piece)

    end = time.perf_counter()
    text = "".join(output)
    output_tokens = approx_token_count(text)

    return {
        "ttft_s": (first_token_at - start) if first_token_at else None,
        "total_s": end - start,
        "output_chars": len(text),
        "output_tokens": output_tokens,
        "output_tok_s": None,
        "wall_output_tok_s": output_tokens / max(end - (first_token_at or start), 1e-9),
        "prompt_tokens": approx_token_count(prompt),
        "prompt_tok_s": None,
        "load_s": None,
        "raw_provider_metrics": {},
    }


def machine_info() -> dict[str, str]:
    darwin_release = platform.release()
    info = {
        "system": platform.system(),
        "release": darwin_release,
        "darwin_release": darwin_release,
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": platform.python_version(),
    }
    try:
        macos_version = subprocess.check_output(["sw_vers", "-productVersion"], text=True).strip()
        info["macos_version"] = macos_version
    except Exception:
        pass
    try:
        chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        info["cpu"] = chip
    except Exception:
        pass
    try:
        mem = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
        info["memory_gb"] = f"{int(mem) / 1024**3:.1f}"
    except Exception:
        pass
    return info


def load_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise SystemExit(f"Config not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    index = (len(values) - 1) * pct
    low = int(index)
    high = min(low + 1, len(values) - 1)
    if low == high:
        return values[low]
    return values[low] + (values[high] - values[low]) * (index - low)


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (row["provider"], row["model"], row["prompt_name"])
        groups.setdefault(key, []).append(row)

    summary = []
    for (provider, model, prompt_name), group in sorted(groups.items()):
        for metric in ["ttft_s", "total_s", "output_tok_s", "wall_output_tok_s", "prompt_tok_s"]:
            values = [row[metric] for row in group if isinstance(row.get(metric), (int, float))]
            if values:
                summary.append(
                    {
                        "provider": provider,
                        "model": model,
                        "prompt_name": prompt_name,
                        "metric": metric,
                        "runs": len(values),
                        "mean": statistics.fmean(values),
                        "median": statistics.median(values),
                        "p90": percentile(values, 0.90),
                    }
                )
    return summary


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    public_rows = []
    for row in rows:
        public_rows.append({key: value for key, value in row.items() if key != "raw_provider_metrics"})
    fieldnames = sorted({key for row in public_rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(public_rows)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark local LLM performance on macOS.")
    parser.add_argument("--provider", choices=["ollama", "lmstudio", "omlx"], required=True)
    parser.add_argument("--model", required=True, help="Model name as exposed by the provider.")
    parser.add_argument("--base-url", help="Provider base URL.")
    parser.add_argument("--config", type=Path, default=Path("bench_config.json"))
    parser.add_argument("--runs", type=int, default=3, help="Measured runs per prompt.")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup runs per prompt, excluded from output.")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--api-key", help="Bearer token for providers that require auth. Not written to result files.")
    parser.add_argument(
        "--api-key-env",
        default="OMLX_API_KEY,OPENAI_API_KEY",
        help="Comma-separated env vars to check when --api-key is omitted.",
    )
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--label", default="", help="Optional machine/run label, e.g. m4pro-48gb.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    base_url = args.base_url
    if not base_url:
        default_base_urls = {
            "ollama": "http://127.0.0.1:11434",
            "lmstudio": "http://127.0.0.1:1234",
            "omlx": "http://127.0.0.1:8000",
        }
        base_url = default_base_urls[args.provider]
    api_key = args.api_key
    if not api_key and args.provider == "omlx":
        for env_name in [name.strip() for name in args.api_key_env.split(",") if name.strip()]:
            api_key = os.environ.get(env_name)
            if api_key:
                break
    spec = RunSpec(args.provider, args.model, base_url, args.temperature, args.seed, api_key)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    slug = f"{timestamp}-{args.label or platform.node()}-{args.provider}-{args.model}".replace("/", "_").replace(" ", "_")
    jsonl_path = args.out_dir / f"{slug}.jsonl"
    csv_path = args.out_dir / f"{slug}.csv"
    summary_path = args.out_dir / f"{slug}-summary.csv"

    rows: list[dict[str, Any]] = []
    print(f"Machine: {json.dumps(machine_info(), ensure_ascii=False)}")
    print(f"Provider: {args.provider}  Model: {args.model}  Base URL: {base_url}")

    runner = run_ollama if args.provider == "ollama" else run_openai_compatible
    for prompt_case in config["prompts"]:
        name = prompt_case["name"]
        prompt = prompt_case["prompt"]
        max_tokens = int(prompt_case.get("max_tokens", 256))
        total_runs = args.warmup + args.runs
        for index in range(total_runs):
            phase = "warmup" if index < args.warmup else "measured"
            print(f"[{name}] {phase} {index + 1}/{total_runs}", flush=True)
            try:
                metrics = runner(spec, prompt, max_tokens, args.timeout)
            except urllib.error.URLError as exc:
                raise SystemExit(f"Provider request failed: {exc}") from exc
            if phase == "warmup":
                continue
            row = {
                "label": args.label,
                "provider": args.provider,
                "model": args.model,
                "base_url": base_url,
                "prompt_name": name,
                "max_tokens": max_tokens,
                "run": index - args.warmup + 1,
                "timestamp": timestamp,
                **machine_info(),
                **metrics,
            }
            rows.append(row)
            print(
                f"  ttft={fmt_seconds(row['ttft_s'])} total={fmt_seconds(row['total_s'])} "
                f"wall_out={fmt_tok_s(row['wall_output_tok_s'])}",
                flush=True,
            )

    write_jsonl(jsonl_path, rows)
    write_csv(csv_path, rows)
    write_csv(summary_path, summarize(rows))
    print(f"\nWrote {jsonl_path}")
    print(f"Wrote {csv_path}")
    print(f"Wrote {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
