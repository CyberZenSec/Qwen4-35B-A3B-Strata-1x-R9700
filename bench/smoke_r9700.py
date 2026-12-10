#!/usr/bin/env python3
"""Smoke, concurrency (c=1/4/6/8), and optional GPU vision benchmark for a live R9700 Strata server."""
import argparse
import base64
import concurrent.futures
import json
import struct
import time
import urllib.request
import zlib

PROMPTS = [
    "Write a Python implementation of a Red-Black tree with insert and search.",
    "Write a Python implementation of a lock-free ring buffer with unit tests.",
    "Write a Python implementation of Dijkstra shortest path with binary heap.",
    "Write a Python implementation of an HTTP/1.1 chunked transfer parser.",
    "Write a Python implementation of a B+ tree index with range queries.",
    "Write a Python implementation of a consistent hashing ring with virtual nodes.",
    "Write a Python implementation of a Merkle tree with proof verification.",
    "Write a Python implementation of a trie with wildcard prefix search.",
]


def make_png_b64(w, h, fn):
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        for x in range(w):
            raw.extend(fn(x, y, w, h))

    def chunk(tag, data):
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 1)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def call_chat(url, model, messages, max_tokens=256):
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=240) as resp:
        d = json.loads(resp.read().decode())
    dt = time.perf_counter() - t0
    return d["usage"]["completion_tokens"], dt, d["choices"][0]["message"].get("content", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18041")
    ap.add_argument("--model", default="qwen4-35b-a3b-ud-iq4_xs")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--lanes", default="4,6", help="Comma-separated concurrency levels (e.g. 4,6 or 4,6,8)")
    ap.add_argument("--vision", action="store_true", help="Also run a synthetic GPU vision accuracy + 8-image check")
    args = ap.parse_args()

    with urllib.request.urlopen(f"{args.url.rstrip('/')}/health", timeout=10) as resp:
        print("HEALTH:", resp.read().decode().strip())

    # Solo warmup + measured c=1
    for i, max_tok in enumerate((64, 400)):
        ct, dt, _ = call_chat(args.url, args.model, [{"role": "user", "content": PROMPTS[0]}], max_tok)
        tag = "warmup" if i == 0 else "c=1 code"
        print(f"{tag}: {ct} tok in {dt:.2f}s -> {ct / dt:.1f} tok/s")

    # Concurrent lanes
    for conc in [int(x) for x in args.lanes.split(",") if x.strip()]:
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
            res = list(
                ex.map(
                    lambda p: call_chat(args.url, args.model, [{"role": "user", "content": p}], args.max_tokens),
                    PROMPTS[:conc],
                )
            )
        wall = time.perf_counter() - t0
        tot = sum(r[0] for r in res)
        print(f"c={conc}: {tot} tok in {wall:.2f}s -> {tot / wall:.1f} tok/s agg ({tot / wall / conc:.1f}/stream)")

    if args.vision:
        acc_img = make_png_b64(
            512,
            384,
            lambda x, y, w, h: (255, 240, 0)
            if (w // 3 <= x <= 2 * w // 3 and h // 3 <= y <= 2 * h // 3)
            else ((220, 20, 20) if x < w // 2 else (20, 60, 230)),
        )
        ct, dt, reply = call_chat(
            args.url,
            args.model,
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": acc_img}},
                        {"type": "text", "text": "List the three main colors and their positions (left, right, center)."},
                    ],
                }
            ],
            80,
        )
        ok = all(c in reply.lower() for c in ("red", "blue", "yellow"))
        print(f"vision color check ({'PASS' if ok else 'FAIL'}) in {dt:.2f}s: {reply.strip()!r}")

        imgs = [
            make_png_b64(
                640,
                480,
                lambda x, y, w, h, k=100 + i: (
                    ((40 + (k * 37) % 200), (60 + (k * 53) % 180), (80 + (k * 71) % 160))
                    if ((x // 40) + (y // 40) + k) % 2 == 0
                    else ((20 + (k * 29) % 200), (200 - (k * 17) % 160), (220 - (k * 43) % 180))
                ),
            )
            for i in range(8)
        ]
        content = [{"type": "image_url", "image_url": {"url": u}} for u in imgs] + [
            {"type": "text", "text": "How many images did I send you? Answer with just the number."}
        ]
        ct, dt, reply = call_chat(args.url, args.model, [{"role": "user", "content": content}], 24)
        print(f"vision 8x 640x480: {dt:.2f}s ({dt * 1000 / 8:.1f} ms/img e2e) -> reply={reply.strip()!r}")


if __name__ == "__main__":
    main()
