#!/usr/bin/env python3
# Copyright 2026 GPTware
# SPDX-License-Identifier: Apache-2.0
"""Long-context lossless gate: drafts ON vs OFF on ~11k-token documents (crosses the dense->sparse boundary).

Four questions, 192 greedy tokens each. Exits 1 on any difference. Needs --bin/--pack/--drafter.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

a = C.common_args(__doc__, 8085)
a.add_argument("--tokens", type=int, default=192)
a.add_argument("--long-tokens", type=int, default=11000)
args = a.parse_args()
if not (args.bin and args.pack):
    raise SystemExit("pass --bin and --pack")

QUESTIONS = [
    "Summarize the sections above in five bullet points.",
    "Write Python code that implements the first task described above.",
    "List every distinct programming task mentioned above.",
    "Continue the story from the last prose request above.",
]
base_text = "\n\n".join(p for ps in C.PROMPTS.values() for p in ps)
doc = []
while sum(len(s) for s in doc) < args.long_tokens * 4:
    doc.append(f"Section {len(doc)}.\n{base_text}")
DOC = "\n\n".join(doc)

def run(drafter):
    s = C.Server(args.bin, args.pack, drafter, port=args.port, context=args.context,
                 parallel=args.parallel, gpu=args.gpu, log=f"onofflong_{'on' if drafter else 'off'}.log")
    out = {}
    try:
        for i, q in enumerate(QUESTIONS):
            r = C.chat(s.base, DOC + "\n\n" + q, args.tokens, temp=0.0, thinking=False)
            C.assert_cache_off([r])
            out[f"q{i}"] = r
            print(f"  q{i}: {r['prompt_tokens']} prompt tokens, {r['tokens']} reply tokens")
    finally:
        s.stop()
    return out

on = run(args.drafter)
off = run(None)
same = [k for k in on if on[k]["sha"] == off[k]["sha"]]
for k in on:
    if on[k]["sha"] != off[k]["sha"]:
        print(f"DIFF {k}: on={on[k]['sha'][:12]} off={off[k]['sha'][:12]}")
print(f"long-context drafts ON == OFF {len(same)}/{len(on)} (~{args.long_tokens} prompt tokens)")
C.dump(args, {"long_tokens": args.long_tokens, "same": len(same), "total": len(on)})
sys.exit(0 if len(same) == len(on) else 1)
