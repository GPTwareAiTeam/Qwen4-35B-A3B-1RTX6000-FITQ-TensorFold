#!/usr/bin/env python3
# Copyright 2026 GPTware
# SPDX-License-Identifier: Apache-2.0
"""Shared harness for the Qwen4-35B-A3B FITQ release benchmarks.

Every measurement goes through the streaming OpenAI endpoint:

  decode tok/s = (completion_tokens - 1) / (t_last_token - t_first_token)
  TTFT         = t_first_token - t_request
  end-to-end   = completion_tokens / (t_end - t_request)

and every request must report cached prompt tokens 0. Servers launched by these harnesses always run with
--prompt-cache-gib 0, and the harness fails if the server log does not say prompt_cache_mib=0.

Point a harness at a running server with --url, or let it start one with --bin/--pack/--drafter.
"""
import argparse, contextlib, hashlib, json, os, statistics as st, subprocess, sys, time, urllib.request

PROMPTS = {
    "code": [
        "Write a complete Python class implementing an LRU cache with get and put, with type hints and docstrings.",
        "Implement a Python function that parses an arithmetic expression into an AST and evaluates it, with precedence.",
        "Write a C function that merges two sorted linked lists, iteratively, with comments.",
        "Write a Python asyncio producer/consumer pipeline with bounded queues and graceful shutdown.",
    ],
    "math": [
        "Solve step by step: a train leaves at 3pm at 80 km/h, another at 4pm at 100 km/h on the same track. When does the second catch up?",
        "Compute the integral of x^2 sin(x) dx by parts, showing every step, then check by differentiating.",
        "A bag has 3 red and 5 blue balls. Draw two without replacement. What is the probability both are red? Explain.",
        "Find all real solutions to x^3 - 6x^2 + 11x - 6 = 0 and verify each one.",
    ],
    "json": [
        "Return a JSON array of 10 objects with fields id, name, email, city for fictional users.",
        "Return a JSON object describing a REST API for a bookstore with endpoints, methods, and status codes.",
        "Produce a JSON schema for a recipe with ingredients, steps and nutrition, as strict JSON only.",
        "Return JSON: a list of 20 countries with capital, population and currency codes.",
    ],
    "prose": [
        "Write a short story about a lighthouse keeper who finds a message in a bottle.",
        "Write a vivid scene about a night market in the rain, focusing on smells and sounds.",
        "Write a letter from an old sailor to his granddaughter about the sea.",
        "Describe a walk through an autumn forest in four paragraphs, in a calm literary style.",
    ],
    "chat": [
        "Summarize the causes of the French Revolution in detail.",
        "What should I cook for dinner tonight? Give me several ideas and a quick recipe.",
        "Explain how a hash map works to a curious teenager.",
        "Give me a practical weekly plan to start running, including pacing and rest days.",
    ],
}

PUB_PROMPTS = {
    "prose": "Write a detailed essay on the history of the printing press and its effect on Europe.",
    "code": "Write a complete Python module implementing a red-black tree with insert, delete, search and "
            "in-order iteration, plus unit tests.",
    "reasoning": "A train leaves city A at 9:00 at 80 km/h and another leaves city B, 500 km away, at 10:30 at "
                 "120 km/h towards A. When and where do they meet? Show your reasoning.",
    "btree": "Write a clear, detailed technical explanation of how B-trees work in modern relational databases, "
             "including page splits and concurrency control.",
    "lru": "Write a complete, well-structured Python implementation of an LRU cache with TTL expiration and "
           "thread safety, plus unit tests.",
}

OURS = {
    "code": "Write a complete Python class implementing an LRU cache with get and put, with type hints and docstrings.",
    "prose": "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "json": "Return a JSON array of 10 objects with fields id, name, email, city for fictional users. "
            "Return only the JSON.",
}

TTFT_BASES = [
    ("The quick brown fox jumps over the lazy dog near the riverbank while the sun sets behind the distant hills. "
     "In a quiet corner of the old library, a child reads about stars and planets, wondering how far away they "
     "truly are. The wind carries leaves across the empty street, and somewhere a bell tolls the hour. Numbers "
     "help us count what we have: apples, books, days of the week. When the rain begins to fall, the cat curls up "
     "by the window and watches the drops slide down the glass, one after another, until the sky turns gray."),
    ("Python is a versatile programming language used for web development, data analysis, and machine learning. "
     "A simple function adds two numbers and returns the result; a loop iterates over a list and prints each "
     "element. Variables hold values of different types: integers, strings, floats, and booleans. Dictionaries "
     "map keys to values, and lists keep items in order. Error handling catches exceptions so the program does "
     "not crash. Files can be read and written, and modules organize code into reusable pieces. Testing ensures "
     "that each part works as expected before the whole system is deployed to production."),
    ("Once upon a time, in a village by the sea, the fishermen mended their nets while the children played on the "
     "beach. The market square filled with stalls selling bread, fruit, and colorful cloth. An old sailor told "
     "stories of distant islands and storms at night. In the harbor, boats rocked gently on the waves, their "
     "masts swaying in the breeze. The lighthouse stood at the edge of the pier, a warning and a guide for "
     "travelers. When evening came, lanterns were lit one by one, and the village slowly fell asleep under the "
     "stars."),
]

EDIT_FUNC = '''def summarize_sales(records, region, fiscal_year):
    """Aggregate sales records for a region and fiscal year.

    Records are dictionaries with keys 'region', 'channel', 'amount' and
    'date'. The function filters by region and fiscal year, groups the
    remaining amounts by channel, and returns a dictionary with the
    per-channel totals, the grand total, the average transaction size
    and the number of records counted. Inputs are assumed well-formed.
    """
    if not records:
        return {"channels": {}, "total": 0.0, "average": 0.0, "count": 0}
    totals = {}
    count = 0
    total = 0.0
    for record in records:
        if record.get("region") != region:
            continue
        date = record.get("date", "")
        if not date.startswith(str(fiscal_year)):
            continue
        channel = record.get("channel", "unknown")
        amount = float(record.get("amount", 0))
        if amount < 0:
            amount = 0.0
        totals[channel] = totals.get(channel, 0.0) + amount
        total += amount
        count += 1
    channels = {}
    for channel in sorted(totals):
        channels[channel] = round(totals[channel], 2)
    if total > 100000:
        channels["large_account"] = True
    else:
        channels["large_account"] = False
    average = total / count if count else 0.0
    return {"channels": channels, "total": round(total, 2), "average": round(average, 2), "count": count}
'''

EDIT_PROMPT = ("Below is a Python function. Make exactly two edits and return the complete updated "
               "function inside a ```python code block, byte-identical otherwise:\n"
               "1. Rename the variable `total` to `grand_total` everywhere it appears.\n"
               "2. Add a parameter `currency: str = \"USD\"` (after `fiscal_year`) and include "
               '"currency": currency in the returned dictionary.\n\n'
               "```python\n" + EDIT_FUNC + "```\n")


def post(base, path, body, timeout=3600):
    req = urllib.request.Request(base.rstrip("/") + path, json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def chat(base, prompt, max_tokens, temp=None, thinking=False, ignore_eos=False, timeout=3600):
    """One streamed chat completion with first-token timing."""
    body = {"model": "x", "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "stream": True, "stream_options": {"include_usage": True}}
    if temp is not None:
        body["temperature"] = temp
    if thinking is not None:
        body["chat_template_kwargs"] = {"enable_thinking": thinking}
    if ignore_eos:
        body["ignore_eos"] = True
    req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first = last = None
    usage, text = {}, []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ev = json.loads(line[6:])
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                piece = d.get("content") or d.get("reasoning_content") or d.get("reasoning") or ""
                if piece:
                    now = time.perf_counter()
                    first = first or now
                    last = now
                    text.append(piece)
    end = time.perf_counter()
    n = usage.get("completion_tokens") or len(text)
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
    det = usage.get("completion_tokens_details") or {}
    reply = "".join(text)
    return {
        "tokens": n, "prompt_tokens": usage.get("prompt_tokens", 0), "cached": cached,
        "ttft": (first or end) - t0, "decode_s": (last - first) if first and last and last > first else 0.0,
        "tok_s": (n - 1) / (last - first) if first and last and last > first and n > 1 else 0.0,
        "e2e": n / (end - t0) if end > t0 else 0.0,
        "accepted": det.get("accepted_prediction_tokens") or 0,
        "rejected": det.get("rejected_prediction_tokens") or 0,
        "sha": hashlib.sha256(reply.encode()).hexdigest(),
        "text": reply,
    }


def assert_cache_off(recs):
    bad = [r for r in recs if r["cached"]]
    if bad:
        raise SystemExit(f"a request reported cached prompt tokens (max {max(r['cached'] for r in bad)}); "
                         "start the server with --prompt-cache-gib 0 and use a fresh prompt")


class Server:
    """Launch tensorfold-native with the release settings and assert the prompt cache is off."""

    def __init__(self, bin, pack, drafter=None, port=8080, context=65536, parallel=16, gpu=None,
                 log=None, extra=(), env=None, timeout=900):
        self.port = port
        self.base = f"http://127.0.0.1:{port}"
        self.log = log or f"server_{port}.log"
        args = [bin, "serve", pack, "--host", "127.0.0.1", "--port", str(port), "--context", str(context),
                "--parallel", str(parallel), "--kv-cache", "int8", "--prompt-cache-gib", "0"]
        args += ["--drafter", drafter] if drafter else ["--no-drafts"]
        e = dict(os.environ)
        if gpu is not None:
            e["CUDA_VISIBLE_DEVICES"] = str(gpu)
        e.update(env or {})
        self.proc = subprocess.Popen(args + list(extra), env=e, stdout=open(self.log, "w"),
                                     stderr=subprocess.STDOUT)
        for _ in range(timeout):
            if self.proc.poll() is not None:
                raise SystemExit("server exited:\n" + open(self.log).read()[-2000:])
            try:
                urllib.request.urlopen(self.base + "/v1/models", timeout=2).read()
                break
            except Exception:
                time.sleep(1)
        else:
            raise SystemExit("server did not become ready")
        logtext = open(self.log).read()
        if "prompt_cache_mib=0" not in logtext:
            self.stop()
            raise SystemExit(f"{self.log} does not show prompt_cache_mib=0; refusing to measure")

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(5)


@contextlib.contextmanager
def session(a):
    """Attach to --url, or launch --bin with --pack/--drafter."""
    if a.url:
        yield a.url
        return
    if not (a.bin and a.pack):
        raise SystemExit("pass --url, or --bin and --pack")
    s = Server(a.bin, a.pack, a.drafter, port=a.port, context=a.context, parallel=a.parallel,
               gpu=a.gpu, log=a.log)
    try:
        yield s.base
    finally:
        s.stop()


def common_args(desc, port):
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--url", help="attach to a running server instead of launching one")
    ap.add_argument("--bin", help="tensorfold-native binary (launch mode)")
    ap.add_argument("--pack", help="FITQ model pack directory (launch mode)")
    ap.add_argument("--drafter", help="DFlash2 drafter directory (launch mode)")
    ap.add_argument("--port", type=int, default=port)
    ap.add_argument("--context", type=int, default=65536)
    ap.add_argument("--parallel", type=int, default=16)
    ap.add_argument("--gpu", default=None, help="CUDA_VISIBLE_DEVICES for a launched server")
    ap.add_argument("--log", help="server log path (launch mode)")
    ap.add_argument("--out", help="write raw JSON here")
    ap.add_argument("--reps", type=int, default=3)
    return ap


def med(xs):
    return st.median(xs) if xs else 0.0


def spread(xs):
    return (min(xs), max(xs)) if xs else (0.0, 0.0)


def dump(a, payload):
    if a.out:
        with open(a.out, "w") as f:
            json.dump(payload, f, indent=1)
        print(f"wrote {a.out}")
