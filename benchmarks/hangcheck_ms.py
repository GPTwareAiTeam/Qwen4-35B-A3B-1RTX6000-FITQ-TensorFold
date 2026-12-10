#!/usr/bin/env python3
# Copyright 2026 GPTware
# SPDX-License-Identifier: Apache-2.0
"""Hang check: 8 and 16 concurrent streams against --parallel 16, fresh server per rep.

Each request has a 120 s timeout; a timeout, a zero-token reply or a negative latency counts as a hang.
Exits 1 if any hang is seen.
"""
import concurrent.futures as cf, signal, sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

a = C.common_args(__doc__, 8086)
a.set_defaults(reps=2, parallel=16)
a.add_argument("--cap", type=int, default=900, help="hard wall-clock cap for the whole run (seconds)")
args = a.parse_args()
if not (args.bin and args.pack):
    raise SystemExit("pass --bin and --pack")

state = {"srv": None}
def capped(sig, _frm):
    if state["srv"]:
        try:
            state["srv"].stop()
        except Exception:
            pass
    print(f"CAPPED after {args.cap}s; partial results above")
    os._exit(3)
signal.signal(signal.SIGALRM, capped)
signal.alarm(args.cap)

hangs = []
for rep in range(1, args.reps + 1):
    for conc in (8, 16):
        s = C.Server(args.bin, args.pack, args.drafter, port=args.port, context=args.context,
                     parallel=16, gpu=args.gpu, log=f"hang_c{conc}_r{rep}.log")
        state["srv"] = s
        prompts = (C.PROMPTS["code"] * 8)[:conc]
        def one(p):
            t0 = time.time()
            try:
                r = C.chat(s.base, p, 192, temp=0.0, thinking=False, ignore_eos=True, timeout=120)
                return ("ok", r["tokens"], time.time() - t0, r["cached"])
            except Exception as e:
                return ("error", repr(e), time.time() - t0, None)
        try:
            with cf.ThreadPoolExecutor(conc) as pool:
                res = list(pool.map(one, prompts))
        finally:
            state["srv"] = None
            s.stop()
        bad = [r for r in res if r[0] != "ok" or r[1] <= 0 or r[2] < 0 or (r[3] or 0) != 0]
        hangs += bad
        ok = [r[2] for r in res if r[0] == "ok" and r[1] > 0]
        print(f"  c{conc} rep{rep}: {len(res)} requests, {len(bad)} hung/timed-out"
              + (f", ok latencies {min(ok):.1f}..{max(ok):.1f}s" if ok else ""))
        for b in bad:
            print("   BAD:", b)
signal.alarm(0)
print(f"hangs: {len(hangs)}")
C.dump(args, {"hangs": len(hangs), "reps": args.reps})
sys.exit(0 if not hangs else 1)
