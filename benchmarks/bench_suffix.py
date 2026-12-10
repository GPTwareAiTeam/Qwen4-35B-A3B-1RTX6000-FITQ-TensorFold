#!/usr/bin/env python3
# Copyright 2026 GPTware
# SPDX-License-Identifier: Apache-2.0
"""Copy-ahead workloads: JSON records (4 prompts) and a code edit, single stream.

Reports decode tok/s, accepted/proposed drafts (when the server returns them) and the reply hash so a
TF_QWEN4_SUFFIX=0 A/B can be compared reply for reply.
"""
import statistics as S, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

a = C.common_args(__doc__, 8082)
a.set_defaults(reps=5)
args = a.parse_args()
out = {}

with C.session(args) as base:
    for case in ("json", "edit"):
        runs = []
        for _ in range(args.reps):
            prompts = C.PROMPTS["json"] if case == "json" else [C.EDIT_PROMPT]
            rs = []
            for p in prompts:
                r = C.chat(base, p, 2048, temp=0.0, thinking=False)
                C.assert_cache_off([r])
                rs.append(r)
            runs.append(rs)
        flat = [r for run in runs for r in run]
        v = dict(tok_s=S.mean([r["tok_s"] for r in flat]),
                 tokens=S.mean([r["tokens"] for r in flat]),
                 accepted=sum(r["accepted"] for r in flat),
                 proposed=sum(r["accepted"] + r["rejected"] for r in flat),
                 sha=[r["sha"][:16] for r in flat])
        out[case] = v
        print(f"  {case:5s} tok/s {v['tok_s']:7.1f}  tokens {v['tokens']:6.0f}  "
              f"accepted/proposed {v['accepted']}/{v['proposed']}")

C.dump(args, out)
