#!/usr/bin/env python3
# Copyright 2026 GPTware
# SPDX-License-Identifier: Apache-2.0
"""Single-stream prompt suite and concurrency sweep (release tables).

  --suite pub   single-stream table: 3 reps, 1024-token cap (256 for btree/lru), 1 warm-up
  --suite conc  concurrency 1..16 on the prose prompt + " Focus on aspect number i.", 3 reps
  --suite ours  natural prompts: code 1/4 streams, prose 1, JSON 8 streams, 2048-token cap

Decode tok/s is (completion_tokens - 1) / (last token - first token); totals are completion tokens / wall.
"""
import concurrent.futures as cf, statistics as S, sys, time
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import common as C

a = C.common_args(__doc__, 8080)
a.add_argument("--suite", default="all", choices=["pub", "conc", "ours", "all"])
a.set_defaults(reps=3)
args = a.parse_args()
reps = args.reps
out = {}

def one(base, prompt, cap, temp, thinking=None, ignore_eos=False):
    r = C.chat(base, prompt, cap, temp=temp, thinking=thinking, ignore_eos=ignore_eos)
    C.assert_cache_off([r])
    return r

with C.session(args) as base:
    if args.suite in ("pub", "all"):
        print("== single stream, prompt suite (median of %d)" % reps)
        for label, prompt, cap, temp, thinking in (
            ("prose", C.PUB_PROMPTS["prose"], 1024, 0.0, False),
            ("prose_think", C.PUB_PROMPTS["prose"], 1024, 0.0, True),
            ("prose_default", C.PUB_PROMPTS["prose"], 1024, None, None),
            ("code", C.PUB_PROMPTS["code"], 1024, 0.0, False),
            ("code_think", C.PUB_PROMPTS["code"], 1024, 0.0, True),
            ("code_default", C.PUB_PROMPTS["code"], 1024, None, None),
            ("reasoning", C.PUB_PROMPTS["reasoning"], 1024, 0.0, False),
            ("reasoning_think", C.PUB_PROMPTS["reasoning"], 1024, 0.0, True),
            ("reasoning_default", C.PUB_PROMPTS["reasoning"], 1024, None, None),
            ("btree", C.PUB_PROMPTS["btree"], 256, 0.0, False),
            ("lru", C.PUB_PROMPTS["lru"], 256, 0.0, False),
        ):
            one(base, prompt, 64, temp if temp is not None else None, thinking)
            runs = [one(base, prompt, cap, temp, thinking) for _ in range(reps)]
            out[f"pub/{label}"] = dict(tok_s=C.med([r["tok_s"] for r in runs]),
                                       e2e=C.med([r["e2e"] for r in runs]),
                                       ttft=C.med([r["ttft"] for r in runs]),
                                       tokens=C.med([r["tokens"] for r in runs]))
            v = out[f"pub/{label}"]
            print(f"  {label:18s} decode {v['tok_s']:6.1f}  e2e {v['e2e']:6.1f}  tokens {v['tokens']:5.0f}  "
                  f"ttft {v['ttft']:.3f}s")

    if args.suite in ("conc", "all"):
        print("== concurrency, prose prompt (median of %d per point)" % reps)
        for label, temp in (("greedy", 0.0), ("default", None)):
            for n in (1, 2, 4, 8, 12, 16):
                prompts = [f"{C.PUB_PROMPTS['prose']} Focus on aspect number {i}." for i in range(n)]
                agg, per, ttfts = [], [], []
                for _ in range(reps):
                    t0 = time.perf_counter()
                    with cf.ThreadPoolExecutor(n) as pool:
                        rs = list(pool.map(lambda p: C.chat(base, p, 1024, temp=temp), prompts))
                    wall = time.perf_counter() - t0
                    C.assert_cache_off(rs)
                    agg.append(sum(r["tokens"] for r in rs) / wall)
                    per.append(S.median(r["tok_s"] for r in rs if r["tok_s"]))
                    ttfts.append(S.median(r["ttft"] for r in rs))
                v = dict(aggregate=C.med(agg), agg_min=min(agg), agg_max=max(agg),
                         per_stream=C.med(per), ttft_p50=C.med(ttfts))
                out[f"conc/{label}/{n}"] = v
                print(f"  {label:8s} c{n:2d}  total {v['aggregate']:7.1f} ({v['agg_min']:.1f}..{v['agg_max']:.1f})  "
                      f"per-stream {v['per_stream']:6.1f}  ttft p50 {v['ttft_p50']:.3f}s")

    if args.suite in ("ours", "all"):
        print("== natural prompts (mean of %d)" % reps)
        cases = (("code", 1, 2048), ("prose", 1, 2048), ("code", 4, 2048), ("json", 8, 2048))
        for cls, n, cap in cases:
            prompts = [C.PROMPTS[cls][i % len(C.PROMPTS[cls])] + f" ({i+1})" for i in range(n)]
            walls, per, toks = [], [], []
            for _ in range(reps):
                t0 = time.perf_counter()
                with cf.ThreadPoolExecutor(n) as pool:
                    rs = list(pool.map(lambda p: C.chat(base, p, cap, temp=0.0, thinking=False), prompts))
                walls.append(time.perf_counter() - t0)
                C.assert_cache_off(rs)
                per.append(S.median(r["tok_s"] for r in rs if r["tok_s"]))
                toks.append(sum(r["tokens"] for r in rs))
            v = dict(per_user=S.mean(per), total=S.mean([t / w for t, w in zip(toks, walls)]))
            out[f"ours/{cls}/{n}"] = v
            print(f"  {cls:5s} c{n:2d}  per user {v['per_user']:6.1f}  total {v['total']:7.1f}")

C.dump(args, out)
