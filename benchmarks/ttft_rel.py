#!/usr/bin/env python3
# Copyright 2026 GPTware
# SPDX-License-Identifier: Apache-2.0
"""Cold prefill: time to first token from ~1K to ~128K prompt tokens.

Fresh server per round (that is what makes the prompt cold), one request per size, max_tokens 1 with ignore_eos
(the request decodes nothing). Servers run with --prompt-cache-gib 0; the harness checks prompt_cache_mib=0 in
every server log and cached=0 on every request. Prefill rate = prompt_tokens / ttft. --context must exceed the
largest size plus the chat-template tokens (e.g. --context 139264 for 131072). Needs --bin/--pack/--drafter;
--url is not accepted because every round restarts the server.
"""
import statistics as S, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

a = C.common_args(__doc__, 8083)
a.set_defaults(reps=5)
a.add_argument("--sizes", default="1024,4096,8192,16384,32768,65536,131072",
               help="comma-separated target prompt sizes in tokens")
args = a.parse_args()
if args.url:
    raise SystemExit("ttft_rel.py restarts the server every round; pass --bin/--pack/--drafter, not --url")
if not (args.bin and args.pack):
    raise SystemExit("pass --bin and --pack")
sizes = [int(x) for x in args.sizes.split(",")]
if max(sizes) >= args.context:
    raise SystemExit(f"--context {args.context} must exceed the largest size {max(sizes)} plus the chat template")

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
                 parallel=args.parallel, gpu=args.gpu,
                 log=f"{os.path.splitext(args.log)[0] if args.log else 'ttft'}_r{rep}.log")
    try:
        C.chat(s.base, C.TTFT_BASES[0][:200], 1, temp=0.0, thinking=False, ignore_eos=True)  # warm-up
        for i, target in enumerate(sizes):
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
    print(f"  ~{target:6d}  {v['tokens']:7d} tokens  TTFT {v['ttft_median']:.3f}s "
          f"({v['ttft_min']:.3f}-{v['ttft_max']:.3f})  {v['tps_median']:,.0f} tok/s", flush=True)

C.dump(args, out)
