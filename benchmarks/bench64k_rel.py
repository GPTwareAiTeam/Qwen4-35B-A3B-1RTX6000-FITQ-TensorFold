#!/usr/bin/env python3
# Copyright 2026 GPTware
# SPDX-License-Identifier: Apache-2.0
"""64K-context single-stream decode: code, prose and JSON prompts, natural length.

Launch mode starts the server with --context 65536 and the release flags; attach mode uses --url as given.
"""
import statistics as S, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

a = C.common_args(__doc__, 8081)
a.set_defaults(context=65536, reps=3)
args = a.parse_args()
reps = args.reps
out = {}

with C.session(args) as base:
    C.chat(base, "Say hello.", 32, temp=0.0, thinking=False)  # warm-up
    for cls in ("code", "prose", "json"):
        vals, rounds, toks = [], [], []
        for _ in range(reps):
            for prompt in C.PROMPTS[cls]:
                r = C.chat(base, prompt, 1024, temp=0.0, thinking=False)
                C.assert_cache_off([r])
                vals.append(r["tok_s"])
                toks.append(r["tokens"])
                if r["accepted"] or r["rejected"]:
                    rounds.append(r["tokens"] / max(1, r["accepted"] + r["rejected"]))
        v = dict(median_tps=S.median(vals), mean_tps=S.mean(vals),
                 tokens_per_round=(sum(toks) / max(1, len(rounds)) if rounds else 0.0),
                 n=len(vals), runs=vals)
        out[f"natural/{cls}"] = v
        print(f"  {cls:5s} median {v['median_tps']:6.1f} tok/s  mean {v['mean_tps']:6.1f}  "
              f"tok/round {v['tokens_per_round']:.2f}  n={v['n']}")

C.dump(args, out)
