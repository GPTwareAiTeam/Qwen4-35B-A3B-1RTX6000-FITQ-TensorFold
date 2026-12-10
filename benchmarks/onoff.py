#!/usr/bin/env python3
# Copyright 2026 GPTware
# SPDX-License-Identifier: Apache-2.0
"""Lossless-decoding gate: drafts ON vs drafts OFF, greedy, 20 prompts x 192 tokens.

Speculative decoding is lossless when every reply is byte-identical between the two servers. Exits 1 on
any difference. Needs --bin/--pack/--drafter.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

a = C.common_args(__doc__, 8084)
a.add_argument("--tokens", type=int, default=192)
args = a.parse_args()
if not (args.bin and args.pack):
    raise SystemExit("pass --bin and --pack")

prompts = [(f"{cls}{i}", p) for cls, ps in C.PROMPTS.items() for i, p in enumerate(ps)]

def run(drafter):
    s = C.Server(args.bin, args.pack, drafter, port=args.port, context=args.context,
                 parallel=args.parallel, gpu=args.gpu, log=f"onoff_{'on' if drafter else 'off'}.log")
    out = {}
    try:
        for key, p in prompts:
            r = C.chat(s.base, p, args.tokens, temp=0.0, thinking=False)
            C.assert_cache_off([r])
            out[key] = r
    finally:
        s.stop()
    return out

on = run(args.drafter)
off = run(None)
same = [k for k in on if on[k]["sha"] == off[k]["sha"]]
for k in on:
    if on[k]["sha"] != off[k]["sha"]:
        print(f"DIFF {k}: on={on[k]['tokens']} tok off={off[k]['tokens']} tok  on={on[k]['sha'][:12]} off={off[k]['sha'][:12]}")
print(f"drafts ON == OFF {len(same)}/{len(on)}  ({args.tokens} tokens per prompt)"
      + ("  LOSSLESS" if len(same) == len(on) else ""))
C.dump(args, {"tokens": args.tokens, "same": len(same), "total": len(on)})
sys.exit(0 if len(same) == len(on) else 1)
