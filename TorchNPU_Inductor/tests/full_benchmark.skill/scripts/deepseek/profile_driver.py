#!/usr/bin/env python3
"""Drive /start_profile and /stop_profile around a fixed decode workload."""
import argparse
import concurrent.futures
import json
import time
import urllib.request

PROMPT = (
    "The following is a technical note about large language model serving. "
    "It discusses batching, memory management, and the trade-offs between "
    "latency and throughput. " * 12
)


def _get(url, timeout=60):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read().decode()


def _post(url, payload=None, timeout=1800):
    data = json.dumps(payload if payload is not None else {}).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode()


def wait_ready(base, timeout):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            _get(base + "/v1/models", timeout=10)
            return True
        except Exception:
            time.sleep(3)
    return False


def one_request(base, model_name, max_tokens, timeout=600):
    payload = {
        "model": model_name,
        "prompt": PROMPT,
        "max_tokens": max_tokens,
        "temperature": 0,
        "seed": 0,
    }
    started = time.time()
    body = _post(base + "/v1/completions", payload, timeout=timeout)
    return time.time() - started, len(body)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--out", required=True, help="where the timings json goes")
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--requests", type=int, default=16)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--ready-timeout", type=float, default=2400)
    args = ap.parse_args()

    base = args.base_url.rstrip("/")
    if not wait_ready(base, args.ready_timeout):
        raise SystemExit("server did not become ready")

    for _ in range(args.warmup):
        one_request(base, args.model_name, args.max_tokens)

    _post(base + "/start_profile")
    started = time.time()
    durations = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [pool.submit(one_request, base, args.model_name, args.max_tokens) for _ in range(args.requests)]
        for f in concurrent.futures.as_completed(futures):
            durations.append(f.result()[0])
    elapsed = time.time() - started
    _post(base + "/stop_profile")

    result = {
        "requests": args.requests,
        "concurrency": args.concurrency,
        "max_tokens": args.max_tokens,
        "elapsed_s": elapsed,
        "mean_request_s": sum(durations) / len(durations),
    }
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=2)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
