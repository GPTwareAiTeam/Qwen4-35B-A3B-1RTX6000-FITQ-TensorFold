#!/usr/bin/env python3
# Copyright 2026 GPTware
# SPDX-License-Identifier: Apache-2.0
"""Cold prefill: time to first token at ~1k, ~4k and ~16k prompt tokens.

Fresh server per round (that is what makes the prompt cold), one request per size, max_tokens 1.
Prefill rate = prompt_tokens / ttft. Needs --bin/--pack/--drafter; --url is not accepted because every
round restarts the server.
"""
import statistics as S, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

a = C.common_args(__doc__, 8083)
a.set_defaults(reps=5)
args = a.parse_args()
if args.url:
    raise SystemExit("ttft_rel.py restarts the server every round; pass --bin/--pack/--drafter, not --url")
if not (args.bin and args.pack):
    raise SystemExit("pass --bin and --pack")

def count(base, text):
    try:
        return C.post(base, "/v1/tokenize", {"messages": [{"role": "user", "content": text},
                                                          {"role": "assistant", "content": ""}],
                                             "chat_template_kwargs": {"enable_thinking": False}})["count"]
    except Exception:
        return max(1, len(text) // 4)

def build(base, target, i):
    unit = C.TTFT_BASES[i % len(C.TTFT_BASES)]
    n = max(1, target // max(1, count(base, unit)))
    for _ in range(12):
        text = "\n\n".join([unit] * n)
        c = count(base, text)
        if abs(c - target) <= max(8, target // 200):
            return text, c
        step = max(1, abs(target - c) // max(1, count(base, unit)))
        n = n + step if c < target else max(1, n - step)
    return text, c

rows = {}
for rep in range(args.reps):
    s = C.Server(args.bin, args.pack, args.drafter, port=args.port, context=args.context,
                 parallel=args.parallel, gpu=args.gpu, log=f"{os.path.splitext(args.log or 'ttft')[[0][0]]}_r{rep}.log"
                 if args.log else f"ttft_r{rep}.log")
    try:
        C.chat(s.base, C.TTFT_BASES[0][:200], 1, temp=0.0, thinking=False, ignore_eos=True)  # warm-up
        for target, i in ((1024, 0), (4096, 1), (16000, 2)):
            text, approx = build(s.base, target, i)
            r = C.chat(s.base, f"[r{rep}] {text}", 1, temp=0.0, thinking=False, ignore_eos=True)
            C.assert_cache_off([r])
            row = rows.setdefault(target, [])
            row.append(dict(tokens=r["prompt_tokens"] or approx, ttft=r["ttft"],
                            tps=(r["prompt_tokens"] or approx) / r["ttft"] if r["ttft"] else 0.0))
    finally:
        s.stop()

out = {}
for target, row in sorted(rows.items()):
    ttfts = [r["ttft"] for r in row]
    out[target] = dict(tokens=int(S.median([r["tokens"] for r in row])),
                       ttft_median=S.median(ttfts), ttft_min=min(ttfts), ttft_max=max(ttfts),
                       tps_median=S.median([r["tps"] for r in row]))
    v = out[target]
    print(f"  ~{target:5d}  {v['tokens']:6d} tokens  TTFT {v['ttft_median']:.3f}s "
          f"({v['ttft_min']:.3f}-{v['ttft_max']:.3f})  {v['tps_median']:,.0f} tok/s")

C.dump(args, out)
