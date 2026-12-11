"""Replay token agreement or run a paired extraction test against the local server."""

import argparse
import http.client
import json
import random
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def agreement():
    records = {}
    for i, bits in enumerate([4, 8, 8, 4], 1):
        path = (
            ROOT
            / "results/controlled-run-01"
            / f"block-{i}-q{bits}/weight-c1-p256.jsonl"
        )
        block = {}
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["warmup"]:
                continue
            key = row["repeat"], row["request_id"], row["input_token_ids_sha256"]
            if key in block or row["error"] or len(row["generated_token_ids"]) != 64:
                raise ValueError("Invalid weight benchmark record")
            block[key] = tuple(row["generated_token_ids"])
        if len(block) != 24 or (records and records[1].keys() != block.keys()):
            raise ValueError("Incomplete or mismatched blocks")
        records[i] = block
    pairs = [
        (records[a][k], records[b][k]) for a, b in [(1, 2), (4, 3)] for k in records[a]
    ]
    return dict(
        pairs=len(pairs),
        identical=sum(a == b for a, b in pairs),
        unique_prompts=len({k[2] for k in records[1]}),
        distinct_completions=len({seq for pair in pairs for seq in pair}),
    )


def tasks():
    rng = random.Random(5080)
    for i in range(32):
        values = rng.sample(range(100, 1000), 4)
        names = ["oak", "pine", "ash", "elm"]
        target = names[i % 4]
        table = " ".join(f"{n}={v}" for n, v in zip(names, values))
        prompt = (
            "Return only the requested three-digit value.\n"
            "oak=401 pine=802 ash=926 elm=313\nRequested: elm\nValue: 313\n"
            f"{table}\nRequested: {target}\nValue:"
        )
        yield prompt, str(values[i % 4])


def collect(label, path, port):
    # Only the explicitly selected localhost server receives synthetic text.
    with path.open("x") as f:
        for prompt, _ in tasks():
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
            try:
                payload = dict(
                    model="bench",
                    prompt=prompt,
                    temperature=0,
                    max_tokens=12,
                    stop=["\n"],
                )
                start = time.perf_counter()
                conn.request(
                    "POST",
                    "/v1/completions",
                    json.dumps(payload),
                    {"Content-Type": "application/json"},
                )
                response = conn.getresponse()
                if response.status != 200:
                    raise RuntimeError(
                        f"Server returned {response.status}, discard partial run"
                    )
                result = json.loads(response.read())
                elapsed = time.perf_counter() - start
                row = dict(
                    label=label,
                    prompt=prompt,
                    output=result["choices"][0]["text"],
                    model=result.get("model"),
                    seconds=elapsed,
                )
                print(json.dumps(row), file=f, flush=True)
            finally:
                conn.close()


def score(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != 32 or len({r["label"] for r in rows}) != 1:
        raise ValueError("Expected one complete labeled trial")
    results = []
    for row, (prompt, expected) in zip(rows, tasks(), strict=True):
        if row["prompt"] != prompt:
            raise ValueError("Prompt order or content changed")
        results.append(row["output"].strip() == expected)
    return rows[0]["label"], results


def compare(left, right):
    a, x = score(left)
    b, y = score(right)
    if a == b:
        raise ValueError("Choose different trial labels")
    outcomes = Counter(
        "both" if l and r else "left_only" if l else "right_only" if r else "neither"
        for l, r in zip(x, y, strict=True)
    )
    return dict(
        left=a,
        right=b,
        left_correct=sum(x),
        right_correct=sum(y),
        total=len(x),
        paired=dict(outcomes),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("agreement")
    run = sub.add_parser("collect")
    run.add_argument("label")
    run.add_argument("file", type=Path)
    run.add_argument("--port", type=int, default=8011)
    pair = sub.add_parser("compare")
    pair.add_argument("left", type=Path)
    pair.add_argument("right", type=Path)
    args = parser.parse_args()
    if args.action == "collect":
        collect(args.label, args.file, args.port)
    else:
        print(
            json.dumps(
                agreement()
                if args.action == "agreement"
                else compare(args.left, args.right),
                indent=2,
            )
        )
