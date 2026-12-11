#!/usr/bin/env python3
# Copyright 2026 GPTware
# SPDX-License-Identifier: Apache-2.0
"""Decode matrix: users x content type, greedy or default sampling, natural stop capped at --tokens per request.

`conc` concurrent streamed requests of one natural prompt per content type (each request gets its own nonce, so no
request reuses another's prefix), `--reps` repetitions per cell. Replies stop at the model's own end of sequence
(ignore_eos=false, no min_tokens) or at max_tokens = --tokens (default 512), whichever comes first.

  aggregate tok/s = (all completion tokens - conc) / (last stream's end - first stream's first token)
  per stream      = median over streams of (completion tokens - 1) / its decode time
  ttft            = median over streams of time to first token

Usage:
  final_rel.py --bin ./out/native/bin/tensorfold-native --pack ./weights/pack --drafter ./weights/drafter
  final_rel.py --url http://127.0.0.1:8080 --conc 1,2,4,8,12,16
"""
import concurrent.futures as cf, json, os, statistics as S, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C


def nonce():
    return os.urandom(5).hex()


def cell(base, prompt, conc, tokens, greedy, reps):
    runs = []
    for _ in range(reps):
        t0 = time.perf_counter()
        with cf.ThreadPoolExecutor(conc) as pool:
            rs = list(pool.map(lambda _: C.chat(base, f"<!--{nonce()}-->\n{prompt}", tokens,
                                                temp=0.0 if greedy else None, thinking=False), range(conc)))
        wall = time.perf_counter() - t0
        C.assert_cache_off(rs)
        n = sum(r["tokens"] for r in rs)
        first = t0 + min(r["ttft"] for r in rs)
        last = t0 + max(r["ttft"] + r["decode_s"] for r in rs)
        runs.append(dict(agg=(n - conc) / (last - first) if last > first else 0.0,
                         e2e=n / wall,
                         per=S.median(r["tok_s"] for r in rs if r["tok_s"]),
                         ttft=S.median(r["ttft"] for r in rs)))
    return dict(aggregate=C.med([r["agg"] for r in runs]),
                agg_min=min(r["agg"] for r in runs), agg_max=max(r["agg"] for r in runs),
                e2e=C.med([r["e2e"] for r in runs]),
                per_stream=C.med([r["per"] for r in runs]),
                ttft=C.med([r["ttft"] for r in runs]))


a = C.common_args(__doc__, 8087)
a.add_argument("--conc", default="1,2,4,8,12,16")
a.add_argument("--tags", default="prose,chat,code,math")
a.add_argument("--sampling", default="greedy", choices=["greedy", "preset", "both"])
a.add_argument("--tokens", type=int, default=512)
a.set_defaults(reps=3)
args = a.parse_args()

out = {}
with C.session(args) as base:
    C.chat(base, "Warm-up.", 32, temp=0.0, thinking=False)
    for sampling in (["greedy", "preset"] if args.sampling == "both" else [args.sampling]):
        greedy = sampling == "greedy"
        for conc in [int(x) for x in args.conc.split(",")]:
            for tag in args.tags.split(","):
                v = cell(base, C.PROMPTS[tag][0], conc, args.tokens, greedy, args.reps)
                out[f"{sampling}/{tag}/{conc}"] = v
                print(f"{sampling:6s} {tag:5s} c{conc:2d}  aggregate {v['aggregate']:7.1f} "
                      f"({v['agg_min']:.1f}..{v['agg_max']:.1f})  per stream {v['per_stream']:6.1f}  "
                      f"ttft {v['ttft']:.3f}s", flush=True)
        print(f"== {sampling} table (aggregate tok/s)")
        print("users | " + " | ".join(args.tags.split(",")))
        for conc in [int(x) for x in args.conc.split(",")]:
            row = [f"{out[f'{sampling}/{t}/{conc}']['aggregate']:.0f}" for t in args.tags.split(",")]
            print(f"{conc} | " + " | ".join(row))

C.dump(args, out)
