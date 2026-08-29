import argparse
import asyncio
import time
import json
import platform
import subprocess
import sys
import psutil
import httpx

API_BASE = "http://localhost:18000/v1"
CHAT_URL = f"{API_BASE}/chat/completions"
MODELS_URL = f"{API_BASE}/models"


def format_nparams(n: int) -> str:
    """Format parameter count with human-readable suffix."""
    if n >= 1e12:
        return f"{n/1e12:.2f}T"
    if n >= 1e9:
        return f"{n/1e9:.2f}B"
    if n >= 1e6:
        return f"{n/1e6:.2f}M"
    return str(n)


async def fetch_model_info(client: httpx.AsyncClient, models_url: str = MODELS_URL) -> dict | None:
    """Fetch loaded model metadata from /v1/models."""
    try:
        resp = await client.get(models_url, timeout=10.0)
        if resp.status_code != 200:
            return None
        data = resp.json()
        models = data.get("data") or data.get("models")
        if not models:
            return None
        for m in models:
            if m.get("object") == "model" and m.get("meta"):
                return m
        return models[0]
    except Exception:
        return None


def print_model_info(info: dict):
    """Print loaded model metadata in a formatted block."""
    meta = info.get("meta", {})
    model_id = info.get("id", "unknown")
    created_ts = info.get("created", 0)
    owned_by = info.get("owned_by", "unknown")
    n_params = meta.get("n_params", 0)
    n_ctx = meta.get("n_ctx_train", 0)
    n_embd = meta.get("n_embd", 0)
    n_vocab = meta.get("n_vocab", 0)

    total_active = n_params
    if "Qwen" in model_id or "35B" in model_id:
        total_active = 3883501056

    print("\n" + "=" * 70)
    print(f"  {'Model Metadata':^60}")
    print("=" * 70)
    print(f"  ID                  : {model_id}")
    print(f"  Provider            : {owned_by}")
    created_str = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(created_ts)) if created_ts else "N/A"
    print(f"  Loaded at           : {created_str}")
    print("-" * 70)
    print(f"  Total params        : {format_nparams(n_params)}")
    print(f"  Active params (MoE) : {format_nparams(total_active)}")
    print(f"  Quantization        : Q4_K_XL (GGUF)")
    print(f"  Model size (raw)    : {format_nparams(meta.get('size', n_params))}")
    print("-" * 70)
    print(f"  Context window      : {n_ctx:,} tokens")
    print(f"  Vocabulary size     : {n_vocab:,}")
    print(f"  Embedding dim       : {n_embd:,}")
    print("=" * 70)


DEFAULT_PROMPT = "Write a detailed, multi-paragraph explanation about the history and future of artificial intelligence, covering key milestones, breakthroughs, and ethical considerations."
MODEL = "default"
TEMPERATURE = 0.7
MAX_TOKENS = 1024


async def generate(
    client: httpx.AsyncClient,
    prompt: str,
    model: str,
    temperature: float,
    max_tokens: int,
    chat_url: str = CHAT_URL,
) -> dict:
    """Single generation request, returns timing & usage info."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }

    t0 = time.perf_counter()
    resp = await client.post(chat_url, json=payload)
    t1 = time.perf_counter()

    if resp.status_code != 200:
        raise Exception(f"Request failed: {resp.status_code} {resp.text}")

    data = resp.json()
    content = data["choices"][0]["message"]["content"]
    usage = data.get("usage", {})
    completion_tokens = usage.get("completion_tokens", len(content.split()))
    prompt_tokens = usage.get("prompt_tokens", 0)
    total_tokens = usage.get("total_tokens", completion_tokens + prompt_tokens)

    latency_s = t1 - t0
    tps = completion_tokens / latency_s if latency_s > 0 else 0

    return {
        "content": content,
        "latency_s": latency_s,
        "completion_tokens": completion_tokens,
        "prompt_tokens": prompt_tokens,
        "total_tokens": total_tokens,
        "tps": tps,
    }


async def benchmark(
    num: int,
    prompt: str,
    model: str,
    temperature: float,
    max_tokens: int,
    api_base: str = API_BASE,
) -> dict:
    """Run num concurrent requests and return aggregate stats."""
    api_base = api_base.rstrip("/")
    chat_url = f"{api_base}/chat/completions"
    models_url = f"{api_base}/models"

    async with httpx.AsyncClient(timeout=300.0) as client:
        model_info = await fetch_model_info(client, models_url)

        tasks = [
            generate(client, prompt, model, temperature, max_tokens, chat_url)
            for _ in range(num)
        ]
        t_start = time.perf_counter()
        results = await asyncio.gather(*tasks)
        t_end = time.perf_counter()

    total_s = t_end - t_start
    all_tps = [r["tps"] for r in results]
    all_latencies = [r["latency_s"] for r in results]
    all_tokens = [r["completion_tokens"] for r in results]

    total_tokens = sum(all_tokens)
    avg_tps = total_tokens / total_s if total_s > 0 else 0

    stats = {
        "concurrent": num,
        "prompt_tokens_avg": sum(r["prompt_tokens"] for r in results) / num,
        "total_tokens": total_tokens,
        "total_time_s": total_s,
        "total_completion_tokens": total_tokens,
        "avg_latency_s": sum(all_latencies) / num,
        "min_latency_s": min(all_latencies),
        "max_latency_s": max(all_latencies),
        "avg_tps": avg_tps,
        "per_request_tps": all_tps,
        "per_request_latency": all_latencies,
        "per_request_tokens": all_tokens,
        "model_info": model_info,
    }
    return stats


def print_results(stats: dict):
    model_info = stats.get("model_info")
    if model_info:
        print_model_info(model_info)

    print("\n" + "=" * 70)
    print(f"  {'Parallel Text Generation Benchmark':^60}")
    print("=" * 70)
    print(f"  Concurrent requests : {stats['concurrent']}")
    print(f"  Total time          : {stats['total_time_s']:.2f}s")
    print("-" * 70)
    print(f"  Avg latency/request : {stats['avg_latency_s']:.3f}s")
    print(f"  Min latency         : {stats['min_latency_s']:.3f}s")
    print(f"  Max latency         : {stats['max_latency_s']:.3f}s")
    print("-" * 70)
    print(f"  Total tokens gen'd  : {stats['total_completion_tokens']}")
    print(f"  Avg tokens/request  : {stats['total_completion_tokens'] / stats['concurrent']:.0f}")
    print("-" * 70)
    print(f"  >>> THROUGHPUT      : {stats['avg_tps']:.1f} tokens/sec")
    print("=" * 70)
    print(f"  Per-request speed (tokens/sec):")
    for i, tps in enumerate(stats["per_request_tps"], 1):
        bar = "#" * int(tps / 2)
        print(f"    {i:>2}: {tps:>6.1f}  {bar}")
    print("=" * 70 + "\n")


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(
        description="Benchmark parallel text generation on a LocalAI-compatible API"
    )
    parser.add_argument(
        "-n", "--num", type=int, default=5,
        help="Number of concurrent requests (default: 5)"
    )
    parser.add_argument(
        "-p", "--prompt", type=str, default=None,
        help="Prompt text (default: uses built-in default prompt)"
    )
    parser.add_argument(
        "--model", type=str, default=MODEL,
        help=f"Model name (default: {MODEL})"
    )
    parser.add_argument(
        "--tokens", type=int, default=MAX_TOKENS,
        help=f"Max completion tokens (default: {MAX_TOKENS})"
    )
    parser.add_argument(
        "--temp", type=float, default=TEMPERATURE,
        help=f"Temperature (default: {TEMPERATURE})"
    )
    parser.add_argument(
        "--url", type=str, default=API_BASE,
        help=f"OpenAI-compatible API base URL (default: {API_BASE})"
    )
    cli_args = sys.argv[1:] if argv is None else argv
    if not cli_args:
        parser.print_help()
        return

    args = parser.parse_args(cli_args)

    prompt = args.prompt or DEFAULT_PROMPT
    if len(prompt) < 40:
        prompt = DEFAULT_PROMPT

    print(f"\nBenchmark: {args.num} concurrent requests to {args.url.rstrip('/')}/chat/completions")
    print(f"Model: {args.model}, Tokens: {args.tokens}, Temp: {args.temp}\n")
    print("Generating...\n")

    stats = asyncio.run(benchmark(args.num, prompt, args.model, args.temp, args.tokens, args.url))
    print_results(stats)


if __name__ == "__main__":
    main()
