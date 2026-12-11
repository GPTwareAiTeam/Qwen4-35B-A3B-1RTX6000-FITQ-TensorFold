<h1 align="center">Qwen4-35B-A3B (FITQ t4/t6) on 1× RTX PRO 6000 Blackwell Max-Q</h1>

<p align="center">
  <sub>FITQ <code>et4-dt6</code> + DFlash2 · <code>1× 300 W</code> RTX PRO 6000 Blackwell (<code>sm_120</code>) · TensorFold 1.3.10 · 100% lossless greedy decode</sub>
</p>

Serving recipe and reproduction harnesses for **Qwen4-35B-A3B** quantized to **FITQ `et4-dt6`**
(routed experts 4-bit, dense/attention/GDN weights 6-bit, `lm_head` int8; `model.fitq` 39.86 GB), with the
standalone **DFlash2 8.00 bpw** FITQ drafter, on a single 96 GB RTX PRO 6000 Blackwell Max-Q at a 300 W power
limit. Speculative decoding here is **lossless**: with drafts enabled, greedy output is identical to drafts-off
output, token for token.

Every number on this page was measured on **one binary** (`out-final27`), **one GPU**, with the **prompt cache
off** and **natural-length replies**. The tables can be reproduced end to end with the harnesses in
[`benchmarks/`](benchmarks).

## Performance at a glance

One binary (`out-final27`), one GPU, prompt cache off, natural-length replies, 300 W cap. Two timing windows are
reported and they are not interchangeable: **per-stream** tok/s is (completion tokens − 1) / (last token − first
token), which excludes the prompt pass and queueing; **aggregate** tok/s is all streams' completion tokens / wall
time, which includes both. Aggregate is therefore not per-stream × streams. Example: at 4 streams the code case reports 1,200.1 aggregate
and 406.3 per stream, and 406.3 × 4 is larger than the aggregate because the aggregate also carries each
stream's prompt pass and the queueing around it. Every row is repeated with its spread in [Results](#results).

| measurement | result |
|---|---|
| Single stream, code (2048-token cap) | **660.2 tok/s** |
| Single stream, prose | **327.4 tok/s** |
| 4 streams, code | **1,200.1 tok/s** aggregate · **406.3** per stream |
| 8 streams, JSON records | **1,856.2 tok/s** aggregate · **355.8** per stream |
| 16 streams, prose, greedy | **1,710.3 tok/s** aggregate · **130.7** per stream |
| Cold prefill, ~16K prompt | **0.742 s** TTFT · **21,457 tok/s** |
| 64K context, JSON, single stream | **811.1 tok/s** |
| Lossless decoding | drafts on == off: **20/20** short, **4/4** long-context, **0 hangs** at 8 and 16 streams |
| Quality vs BF16 | KLD **0.0457** WikiText-2 / **0.0302** 6-domain; needle **18/18**; task checks below |

Concurrency, 3 reps per point, median. Prose prompt with a per-stream focus suffix, 1024-token cap:

| streams | total tok/s, greedy | total tok/s, default sampling |
|---|---|---|
| 1 | 331.6 | 320.0 |
| 2 | 539.7 | 493.1 |
| 4 | 772.1 | 726.8 |
| 8 | 1,282.2 | 1,182.1 |
| 12 | 1,555.4 | 1,452.6 |
| 16 | **1,710.3** | **1,744.6** |

Every server ran with `--prompt-cache-gib 0`, and every request reported `cached=0`. Details, spreads and
harnesses: [Results](#results), [Exactness](#exactness-and-stability-release-binary),
[Quality & Fidelity](#quality--fidelity).

### Decode matrix, 512 forced tokens (`final.py` method)

> **Provenance:** measured 2026-12-10 on the release binary and pack, after the release suite was frozen.
> It is not part of `RELEASE_NOTES.md`; the release suite sweeps concurrency on the prose prompt only. Kept
> separate and labelled for that reason.

Same streaming method as the Qwen3.8 one-card release: `conc` concurrent requests, one natural prompt per content
type, a fresh nonce per request (no shared prefix), exactly 512 generated tokens, 3 reps per cell, medians.
Aggregate tok/s is (all completion tokens − users) / (last stream's end − first stream's first token); per-stream
medians, min–max and TTFT are in the raw JSON. Server: 16 slots, int8 KV, prompt cache off, DFlash2 on.

Greedy, temperature 0, aggregate tok/s:

| users | prose | chat | code | math |
|---|---|---|---|---|
| 1 | 318 | 370 | 672 | 724 |
| 2 | 515 | 555 | 933 | 1,014 |
| 4 | 725 | 855 | 1,485 | 1,552 |
| 8 | 1,221 | 1,324 | 2,111 | 2,277 |
| 12 | 1,501 | 1,672 | 2,518 | 2,663 |
| 16 | 1,694 | 1,887 | 2,733 | 2,761 |

Default sampling (the checkpoint's `generation_config.json`: temperature 1.0, top_p 0.95, top_k 20), aggregate
tok/s:

| users | prose | chat | code | math |
|---|---|---|---|---|
| 1 | 308 | 359 | 610 | 715 |
| 2 | 479 | 576 | 941 | 922 |
| 4 | 700 | 813 | 1,315 | 1,436 |
| 8 | 1,154 | 1,319 | 1,933 | 2,036 |
| 12 | 1,434 | 1,633 | 2,362 | 2,325 |
| 16 | 1,575 | 1,861 | 2,566 | 2,653 |

These cells force every reply to 512 tokens, so they are not comparable with the natural-length tables above,
which stop at EOS. Raw: [`benchmarks/results/final_rel_out-final27.json`](benchmarks/results/final_rel_out-final27.json),
harness: [`benchmarks/final_rel.py`](benchmarks/final_rel.py).

## Release

| item | value |
|---|---|
| Engine | TensorFold `tensorfold-native` 1.3.10, release branch `qwen4-final` @ `d5fdbbfd763926b6681da5ce78aebb543680e0fc` |
| Patch base | upstream TensorFold `2866350d5c4230832e5f2807f9e78d6172056275` (2026-12-05) |
| Patch | [`patches/tensorfold-qwen4-fitq-sm120.patch`](patches/tensorfold-qwen4-fitq-sm120.patch) (214 files) |
| Binary | `tensorfold-native`, sha256 `ee071fa9114ff0f63049f4d6eb8bb3da37be0f0dbb80bb533c28fb370e837427` |
| Build | `zig build -Dnvcc=<cuda>/bin/nvcc -Dsm=120 -Dcpu=x86_64_v3 -Doptimize=fast -Dstrip=true native` (Zig 0.17.0, nvcc 13.2.78) |
| Model pack | [`GPTware/Qwen4-35B-A3B-FITQ`](https://huggingface.co/GPTware/Qwen4-35B-A3B-FITQ) `et4-dt6`: `model.fitq` 39.86 GB, sha256 `ceb3832ba8e6d59a0b98c08e7e743ba352015169a2f0c58760a5fd5b86f64fbb` (7 more packs in the same repo) |
| Pack bits | **4.294 bpw** across all GPU weights (35.5B params, 19.0 GB): routed experts **4.017 bpw**, dense/attention/GDN/shared/indexer **6-bit**, head 8-bit, embeddings and vision 8-bit rows; the 20.5B-param n-gram table (8-bit, 20.8 GB) is outside that figure: the engine looks it up from host RAM, or copies it to VRAM (its default, ~19.4 GiB) |
| Drafter | `Qwen4-35B-A3B-DFlash2-FITQ-8.00bpw-Morrowmake` (5 layers, block of 8, up to 7 drafts per round), 499 MB, sha256 `074424d6f9fcefbb37cdaa0cf7af6b54b9cbb2db77738b01c6a3dad7a432ef0d` |
| GPU | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (sm_120, 188 SMs, 96 GB), 300 W limit, VBIOS 98.02.6A.00.03 |
| Driver / CUDA | 595.99.02 / CUDA 13.2 |
| Host | Intel Xeon w5-3435X (32 threads), 503 GB RAM, Linux 6.17.0-1033-oem |
| SM clock during the suite | median 2302 MHz under load (578 one-second samples at ≥ 50% utilisation; p05 2122, p95 2340); median board power 269 W |

## How the pack was made

The FITQ `et4-dt6` pack is GPTware's own conversion, calibrated and encoded with GPTware's in-house FITQ
converter.

### Codes

| weights | code | bits | params | size |
|---|---|---|---:|---:|
| Routed experts (all layers) | `t4` (L 32, V 4, keep 2048, constrained endpoints) | 4.017 | 32.2B | 16.18 GB |
| Dense, attention, GDN, shared, indexer, PLE projection, mixer | `t6` | 6.01 | 1.8B | 1.34 GB |
| Head | `plain8` | 8.01 | 0.51B | 0.51 GB |
| Embeddings, vision tower | `int8row` | 8.01 | 0.95B | 0.95 GB |
| Router, norms, small tensors | exact BF16 | 16 | 0.04B | 0.08 GB |
| **All GPU weights** | | **4.294** | 35.5B | **19.0 GB** |
| N-gram (Engram) table (outside the GPU-weight total) | `int8row` | 8.13 | 20.5B | 20.8 GB |

The `.fitq` file is 39.86 GB (whole payload 5.696 bpw).

### Calibration

We built our own calibration corpus for this model rather than reusing another pack's. It is domain-mixed and
weighted across chat, code, math, multilingual, structured output and tool use, and it includes generations the
model produced itself (1,141 accepted replies: chat 177, code 219, math 154, multilingual 176, structured 175,
tools 240). It was decontaminated against the evaluation sets.

A four-arm study picked it: the reference arm (another pack's calibration), an in-house mix, a broad mix
(`C_broad`) and a weighted domain mix. The broad mix won on every held-out set, 5.7% lower WikiText-2 KL than the
reference arm, and about 3% better than the earlier self-calibrated pack on the same rows. The shipped pack uses
that corpus, with two row lengths (256 and 512 tokens), 256 output rows, LDLQ damping 0.01.

### Encoding

- **LDLQ block error feedback** on the input side, 16-column blocks, damping 0.01 (`damp_out` 1.0).
- **Expert chunk 16**, twosided MoE coverage with a 3.0 cap, so every expert row sees the calibration rows it is charged for.
- **Effort per code**, measured on a held-out check: `t4` experts at FITQ's keep-2048 cap (2x measured -0.5% at 2.9x the time); `t6` experts 1x (2x was identical); dense `t6` at 2x.
- **Constrained endpoints** and a 2048-row keep on `t4`, so the trellis does not drift at block boundaries.
- **Pack-level check** before shipping, on the PyTorch path: KL 0.0458 WikiText-2, 0.0349 on a broad 11-domain held-out set, 0.0285 on FITQ held-out text. The live engine lands within +0% / +6% of that (see [Quality & Fidelity](#quality--fidelity)).

The pack header records these settings (`t4` code with L 32 / V 4 / keep 2048, expert chunk 16, `moe_cover_cap`
3.0, `t6` dense, `plain8` head, `int8row` table and vision) together with the converter commit.

## Serve command
```sh
tensorfold-native serve /path/to/Qwen4-35B-A3B-FITQ-et4-dt6-cbroad \
  --drafter /path/to/Qwen4-35B-A3B-DFlash2-FITQ-8.00bpw-Morrowmake \
  --kv-cache int8 --context 65536 --parallel 16 --prompt-cache-gib 0
```

`--prompt-cache-gib 0` is how every benchmark below was run. In production the prompt cache can stay on; it only
affects requests that share a prefix with an earlier one.

## Defaults and kill switches

Every speed feature below is on by default and lossless. Each can be turned off with an environment variable.

| feature | default | off switch |
|---|---|---|
| Measured shared-round draft pricing (multi-stream) | on | `TF_QWEN4_SHARED_COSTS=0` |
| Copy-ahead drafting (proposals copied from earlier context; JSON, edits) | on | `TF_QWEN4_SUFFIX=0` |
| 4-bit drafting head for batches of ≤ 4 streams (draft only; verify keeps the int8 head) | on | `TF_QWEN4_DFLASH2_HEAD4=0`; `TF_QWEN4_DFLASH2_HEAD4_MAX_STREAMS=N` changes the limit (0 = all batches) |
| Restricted drafter vocabulary | on | `TF_QWEN4_DFLASH2_VOCAB=0` |
| One-launch hyper-connection boundary for 17–64 rows | on | `TF_QWEN4_HC_WIDE=0` |
| Persistent hyper-connection boundary (≥ 5 verify rows) | on | `TF_QWEN4_HC_PERSIST=0` |
| Engram n-gram tables on the GPU (~19.4 GiB of VRAM) | on | `TF_QWEN4_ENGRAM_GPU=0` (host lookup path, same output) |

**Where the Engram table lives.** The table is stored in the pack as 8-bit rows and is not part of the 19.0 GB
GPU-weight figure above. At run time the engine copies it into VRAM by default, which uses about **19.4 GiB** on
top of the weights and KV cache and cuts lookup latency. On a 96 GB card with 16 streams that fits; on a smaller card, or when the VRAM is needed for
a longer context, set `TF_QWEN4_ENGRAM_GPU=0`. The host path produces the same output.

## Methodology

- **One binary, one GPU, nothing else running on it.** Each timed run waits until the GPU is at ≤ 2% utilisation
  and below 75 °C for five 30-second samples.
- **Prompt cache off everywhere.** Every server ran with `--prompt-cache-gib 0`. All 17 server logs show
  `prompt_cache_mib=0`, and all 433 logged requests show `cached=0`. The harnesses stop with an error if either
  check fails.
- **Natural length.** Every decode benchmark stops at the model's own end-of-sequence (`ignore_eos=false`), up to
  the `max_tokens` cap listed per table. No reply was padded or forced. The only request with `ignore_eos=true`
  is the prefill probe (`max_tokens=1`), which measures time to first token and decodes nothing.
- **Decode speed** = (completion tokens − 1) / (time of last token − time of first token). This is the server's own
  `tok/s` and is the same formula in every harness. Time to first token is reported separately.
- **Greedy (T=0) unless the table says otherwise.** "Default sampling" uses the model's `generation_config.json`
  (temperature 1.0, top_p 0.95, top_k 20). Speculative decoding speed at T>0 varies more from run to run, because
  sampled text drafts less predictably.
- **Medians.** Each table states its repetition count.
- **Thermals.** The card is a 300 W Max-Q. In the sustained 12- and 16-stream default-sampling runs it reached
  88–89 °C, and the SM clock dropped to 1.95–2.15 GHz for about 70 s (66 of the 578 busy samples). Those rows
  include that throttling; we left it in rather than re-running until we got a cooler result.

## Results

### Single stream, natural prompts (5 reps, median)

Same binary, 2048-token cap, greedy, thinking off. Prompts: an LRU-cache class (code), a lighthouse short story
(prose), 10 fictional JSON user records (8 concurrent). Harness: `benchmarks/pubbench_rel.py --suite ours`.

| case | streams | per stream (decode window) | aggregate (wall) |
|---|---|---|---|
| code | 1 | **660.2** (658.7–661.0) | 606.9 |
| prose | 1 | **327.4** (327.3–327.4) | 325.8 |
| code | 4 | **406.3** (406.1–406.5) | 1200.1 |
| JSON | 8 | **355.8** (354.3–356.1) | 1856.2 |

### Prompt suite, single stream (3 runs, median; 1 warm-up)

1024-token cap (256 for the B-tree and LRU-cache prompts). Harness: `benchmarks/pubbench_rel.py --suite pub`.

| prompt | greedy, thinking off | greedy, thinking on | default sampling | tokens (greedy, thinking off) |
|---|---|---|---|---|
| Prose: history of the printing press | **333.6** | 337.6 | 317.5 | 1024 |
| Code: red-black tree module + tests | **697.9** | 480.7 | 410.8 | 1024 |
| Reasoning: two trains meeting | **745.7** | 778.2 | 682.7 | 547 |
| Prose: how B-trees work (256 tokens) | **388.4** | | | 256 |
| Code: LRU cache with TTL (256 tokens) | **532.2** | | | 256 |

Time to first token for these prompts: 14–18 ms. The default-sampling code row varied most between runs
(388–573 tok/s).

### Concurrency (3 reps per point, median; min–max in brackets)

The printing-press prose prompt with " Focus on aspect number i." appended per stream, 1024-token cap, all streams
started together. Aggregate = all completion tokens / wall time; per stream = median of each stream's (tokens − 1) / decode time. Harness: `benchmarks/pubbench_rel.py --suite pub`.

| streams | aggregate tok/s (wall), greedy | per stream (decode window), greedy | aggregate tok/s (wall), default sampling | per stream (decode window), default sampling | TTFT p50 |
|---|---|---|---|---|---|
| 1 | **331.6** (331.3–331.6) | 333.0 | 320.0 (311.0–350.5) | 321.3 | 0.015 s |
| 2 | **539.7** (526.7–540.7) | 271.4 | 493.1 (489.2–498.1) | 256.2 | 0.022 s |
| 4 | **772.1** (753.9–775.6) | 199.1 | 726.8 (726.7–739.2) | 200.2 | 0.036 s |
| 8 | **1282.2** (1277.6–1285.0) | 164.6 | 1182.1 (1156.4–1198.3) | 162.5 | 0.064 s |
| 12 | **1555.4** (1539.6–1584.2) | 140.0 | 1452.6 (1445.1–1496.7) | 141.1 | 0.092 s |
| 16 | **1710.3** (1702.3–1744.9) | 130.7 | 1744.6 (1695.4–1799.0) | 125.5 | 0.119 s |

### 64K context, single stream (3 reps × 4 prompts = 12 requests per row, median)

Server started with `--context 65536`, 1024-token cap, greedy. Harness: `benchmarks/bench64k_rel.py`.

| content | tok/s | tokens per verify round |
|---|---|---|
| code | **712.4** | 4.56 |
| prose | **312.0** | 1.86 |
| JSON | **811.1** | 5.03 |

### Copy-ahead workloads, single stream (5 reps, mean)

Harness: `benchmarks/bench_suffix.py`.

| case | tok/s | accepted / proposed drafts |
|---|---|---|
| JSON (4 prompts) | **754.1** | 18100 / 27180 |
| Code edit (rename + add a parameter, return the full function) | **1096.3** | 1765 / 1990 |

### Prefill, time to first token (5 rounds, fresh server each round, median)

Harness: `benchmarks/ttft_rel.py`.

| prompt | tokens | TTFT | prefill rate |
|---|---|---|---|
| ~1k | 957 | **0.061 s** (0.060–0.061) | 15,689 tok/s |
| ~4k | 4,089 | **0.193 s** (0.192–0.195) | 21,187 tok/s |
| ~16k | 15,921 | **0.742 s** (0.733–0.746) | 21,457 tok/s |

---

## Quality & Fidelity

Measured on the release binary with the packaged FITQ `et4-dt6` weights, against the BF16 original.

### KL divergence, perplexity and agreement

- **What is measured.** The shipped CUDA engine's own full-vocabulary logits against the BF16 model's, on the same tokens.
- **How the engine logits were read.** A separate evaluation build (not the release binary) adds one environment variable that writes the prompt pass's logits to a file. It changes no computation.
  - The release binary, the evaluation build with the variable off, and the evaluation build with it on produce byte-identical greedy output (20 prompts).
  - The written logits' argmax equals the emitted token.
- **Requests.** Each row is sent as token ids; drafts off, prompt cache off.
- **int8 KV is exercised.** Attention inside the prompt pass reads K/V back from the int8 cache, so the int8 row includes the cache quantization exactly as decoding sees it.
- **Metrics.** Forward KL D(BF16 ‖ engine) and reverse KL over the full 248,320-token vocabulary; top-1 / top-5 (how often the engine's argmax / top-5 contains BF16's argmax); high-confidence flips (BF16 ≥ 90% sure and the engine's argmax differs); perplexity of the actual text.
- **Datasets.** WikiText-2 test, 32 × 2048 tokens (65,504 scored); and a 6-domain held-out set (chat, code, math, structured, tools, multilingual), 21,395 scored assistant tokens.

| set | engine KV cache | forward KL mean | p95 / p99 | reverse KL | top-1 | top-5 | high-confidence flips | perplexity BF16 → engine |
|---|---|---|---|---|---|---|---|---|
| WikiText-2 | **int8 (shipped)** | **0.0457** | 0.169 / 0.529 | 0.0455 | 91.57% | 99.78% | 31 / 20,060 (0.15%) | 7.354 → 7.356 (+0.03%) |
| WikiText-2 | bf16 | 0.0457 | 0.172 / 0.517 | 0.0458 | 91.61% | 99.77% | 33 / 20,060 (0.16%) | 7.354 → 7.345 (−0.12%) |
| 6-domain | **int8 (shipped)** | **0.0302** | 0.124 / 0.362 | 0.0303 | 94.38% | 99.85% | 4 / 11,344 (0.04%) | 3.484 → 3.477 (−0.19%) |
| 6-domain | bf16 | 0.0290 | 0.120 / 0.330 | 0.0296 | 94.41% | 99.82% | 2 / 11,344 (0.02%) | 3.484 → 3.487 (+0.09%) |

6-domain set by domain (engine, int8 KV; samples of 1,075–6,842 tokens each):

| domain | tokens | forward KL | top-1 | top-5 | high-confidence flips | Δ perplexity |
|---|---|---|---|---|---|---|
| chat | 6,842 | 0.0269 | 94.05% | 99.94% | 0 / 3,168 | −0.33% |
| code | 4,011 | 0.0094 | 98.18% | 100.00% | 0 / 2,904 | −0.10% |
| math | 3,809 | 0.0200 | 96.30% | 100.00% | 0 / 2,439 | −0.28% |
| multilingual | 3,392 | 0.0713 | 88.27% | 99.35% | 1 / 1,156 | −1.31% |
| structured | 2,266 | 0.0294 | 93.03% | 99.74% | 0 / 775 | +0.24% |
| tools | 1,075 | 0.0375 | 97.58% | 99.91% | 3 / 902 | +3.37% |

Context for these numbers:

- **BF16 against itself at a different batch size** (pure BF16 numerical noise) measures 0.0252 (WikiText-2) and 0.0188 (6-domain). The shipped engine is 1.6–1.8× that floor.
- **int8 KV cache** changes forward KL against BF16 by +0.000 (WikiText-2) and +0.001 (6-domain). Engine int8 KV vs engine bf16 KV measured directly is 0.026 / 0.017, about the size of the BF16 noise floor.
- **Pack-level simulation** (PyTorch, quantized weights with A8 activations, BF16 n-gram tables and bf16 attention): 0.0458 (WikiText-2), 0.0284 (6-domain), 0.0349 (an 11-domain broad held-out set). The live engine lands within +0% / +6% of it, so the CUDA kernels, the int8 Engram tables on the GPU and the int8 KV cache add almost nothing beyond the weight quantization.

### Needle in a haystack

- **Settings:** shipped configuration (int8 KV, drafter on, prompt cache off, temperature 0, thinking off).
- **Haystack:** natural English text (WikiText-2 test, no repetition), with a fresh random 12-character passcode per cell at 10%, 50% or 90% depth. Prompt sizes were measured with the engine's tokenizer and are within 2% of the target.
- **Pass rule:** the exact passcode appears in the reply.

| context | 10% | 50% | 90% | time per request |
|---|---|---|---|---|
| 4K | ✓ | ✓ | ✓ | 0.2–0.4 s |
| 16K | ✓ | ✓ | ✓ | 0.8–1.0 s |
| 32K | ✓ | ✓ | ✓ | 1.6–1.8 s |
| 64K | ✓ | ✓ | ✓ | 3.4–3.6 s |
| 128K (130,436 tokens) | ✓ | ✓ | ✓ | 7.3 s |
| 256K (258,582 tokens) | ✓ | ✓ | ✓ | 15.6–15.9 s |

**18 / 18 retrieved.** At 256K the server used 44.4 GiB of the card's 96 GB. One 64K reply quoted the passcode inside a sentence instead of alone; the passcode was exact.

### Task checks

Shipped configuration, temperature 0, thinking off. Every check is graded objectively.

| check | result | grading |
|---|---|---|
| Code: 10 small Python functions | **10 / 10** | the generated function is run against 5–7 hidden asserts in a subprocess |
| Math and reasoning: 15 problems | **15 / 15** | exact numeric final answer |
| JSON: 8 schema prompts | **8 / 8 parse, 7 / 8 match the schema** | `jsonschema` validation |
| Multilingual: zh, es, fr, de, ja, ru, ar, hi | **8 / 8** | correct answer, written in the requested script |

- **Drafts on vs off.** All 41 replies are byte-identical with drafts on and drafts off.
- **The JSON miss.** One prompt ("an array of exactly 3 objects with id and active") was answered with `{"error": "Your request was rejected by the safety system."}`. Fed through BF16 token by token, BF16 agrees on 13 of its 14 tokens including the `{"error": "` opening and differs only at the next word ("No", p = 0.51, instead of "Your"), so the refusal is the model's own behaviour, not a quantization artifact.
- **BF16 on the task replies.** Across all 41 replies (3,944 tokens), BF16 picks a different token at 2.0% of positions; 16 of the 41 replies would come out identical under BF16 greedy. The differences are low-margin choices, mostly how an answer starts and line breaks; the engine's answers stay correct on every check above.

### Caveats

- KL and perplexity are measured on prompt-pass (teacher-forced) logits in 2048-token chunks, which read K/V back from the int8 cache. Long-context retrieval is covered separately by the needle test.
- Task-check sample sizes are small (8–15 per category). They are sanity checks, not benchmark scores.
- Code tests ran in a temporary directory with a minimal environment and use no network.

### Exactness and stability gates (release binary)

| gate | result | harness |
|---|---|---|
| Speculative decoding is lossless: drafts-on output == drafts-off greedy output, 20 prompts, 192 tokens | **20/20 identical** | `benchmarks/onoff.py` |
| Long context (~11,000-token prompts), drafts on == off | **4/4 identical** | `benchmarks/onoff_long.py` |
| Hang check: 8 and 16 concurrent streams (`--parallel 16`, 16 active), 2 reps each | **0 hangs** | `benchmarks/hangcheck_ms.py` |

Every change on the path to this release also passed these gates when it shipped. Kernel changes were
byte-compared against the code they replaced, on real weights.

## Progression on this card

Three builds measured back to back in one run with the same harness (3 reps, median, prompt cache off: 9/9 server
logs `prompt_cache_mib=0`, 126/126 requests `cached=0`). Per-stream figures use the decode window; totals use wall time (see [Results](#results)).
out-final5 was the first integrated t4/t6 build
(2026-12-08); out-final21 was the 2026-12-09 midday build.

| case | out-final5 | out-final21 | **out-final27** | final27 vs final5 |
|---|---|---|---|---|
| code, 1 stream (tok/s) | 410.5 | 616.8 | **659.0** | ×1.61 |
| prose, 1 stream (tok/s) | 202.7 | 310.3 | **327.3** | ×1.61 |
| code, 4 streams (per stream, decode window) | 300.3 | 341.1 | **406.1** | ×1.35 |
| JSON, 8 streams (per stream, decode window) | 301.4 | 318.2 | **354.4** | ×1.18 |
| JSON, 8 streams (aggregate, wall) | 1572.7 | 1798.0 | **1822.4** | ×1.16 |

out-final21 and out-final27 produce byte-identical replies (same output hash, same token counts). out-final5
predates row-invariant verify: its drafts-on replies were not identical to greedy, so it generated different text
for the same prompts (1555 vs 1097 tokens for code, 574 vs 757 for prose). Its row compares speed on different
replies to the same prompt.

## Main changes, in shipping order

| change | what it did |
|---|---|
| t6 dense GEMV split-K fill and batched same-input launches; shared expert on a high-priority side stream | brought the t4/t6 pack to parity with t4/t8 at one user |
| Launch folding (MoE 7 → 5 launches/layer, drafter 139 → ~109, GDN and producer folds) | fewer, wider kernels |
| Hyper-connection boundary: 7–8 launches → 3, front half spread over rows × 4 CTAs, PDL with early trigger and weight prefetch before the wait | the largest single-user kernel wins |
| Row-invariant verify (1-row decode uses the multi-row kernels) | made drafts-on output bit-identical to drafts-off |
| Persistent hyper-connection boundary for ≥ 5 verify rows; one-launch boundary for 17–64 rows | multi-stream: c4 +8.1%, c8 +4.3% per stream, c1 unchanged |
| Prefill: tuned split-K for 129–2048-row dense GEMM, right-sized MoE staging, pipelined GDN scan | TTFT |
| Restricted drafter vocabulary, merged drafter trunk launches, Engram tables on the GPU | drafter round cost |
| PDL on three more target-layer edges | single user |
| Calibrated, floored draft pricing and measured shared-round pricing for continuous batching | 4–16 streams |
| Copy-ahead drafting | JSON and code edits |
| 4-bit drafting head for small batches | c1 +0.7–1.0%, c4 +0.5%, c8 flat |

## What the patch contains

The release branch carries **185 commits**; the repo ships their **squashed diff** as one patch, so a clean
checkout of the base plus `git apply` reproduces the release tree exactly.

`patches/tensorfold-qwen4-fitq-sm120.patch`: **214 files, +65,647 / −872**, against
`2866350d5c4230832e5f2807f9e78d6172056275`.

| area | files | lines | what it adds |
|---|---:|---:|---|
| `zig/kernels/cuda/fitq_*` | 38 | +16,460 | FITQ kernels: load, rotate, fuse, decode, prefill, MoE and mix, for `t4`, `t6`, `plain8` and `int8row` codes |
| `zig/kernels/cuda/qwen4_*` | 8 | +17,366 | Qwen4 kernels: hyper-connection boundary (single-launch, persistent and wide), GDN scan, attention, MoE producers, shared-expert paths |
| `zig/kernels/cuda/` (other) | 14 | +1,750 | shared kernel helpers and edits the new paths call |
| `zig/src/cuda/fitq*` | 13 | +5,835 | host bindings, tile planners and work estimators for the FITQ kernels |
| `zig/src/families/qwen4/*` | 33 | +14,548 | the serving family: prompt and decode paths, lanes, DFlash2 drafter, Engram tables, prompt cache, GDN and MoE wiring |
| `zig/src/` (core, server, other) | 87 | +6,994 | API and timing, lane core, I/O, config validation |
| `zig/tests/*` | 12 | +1,756 | host tests and FITQ golden fixtures (`drafter.fitq`, `ends.fitq`, `rows.fitq`, `EXPECTED.json`) |
| build wiring | 6 | +62 | `build.zig` / `zig/build` entries for the new kernels and tests |

The commit history on the release branch is readable per change — `git log --oneline 2866350d5c..d5fdbbfd76` —
and most subjects carry their own measured delta. The patch itself is not split by behaviour; if it is ever sent
upstream it goes as separate pull requests, one behaviour each.

## Known limits

- Default-sampling (T>0) decode varies more between runs than greedy.
- The 300 W Max-Q card throttles thermally under sustained 12–16-stream load (see Methodology).
- The Engram table is copied to VRAM by default (~19.4 GiB, outside the 19.0 GB weight figure).
  `TF_QWEN4_ENGRAM_GPU=0` keeps lookups in host RAM, with the same output.

---

## Quick start

```sh
# 1. build the engine: upstream TensorFold + this recipe's patch
git clone https://github.com/ashhart/TensorFold.git tensorfold
./scripts/build.sh --tensorfold tensorfold --cuda /usr/local/cuda --out ./out

# 2. fetch the release pack (et4-dt6) and the drafter from Hugging Face
./scripts/fetch.sh --dir ./weights --pack et4-dt6 --verify
#    other packs live in the same repo: --pack et3-dt6|et3-dp8|et4-dp8|et4-dt8|et6-dt6|et6-dp8|et6-dt8
#    https://huggingface.co/GPTware/Qwen4-35B-A3B-FITQ

# 3. serve
./scripts/serve.sh --bin ./out/native/bin/tensorfold-native \
  --pack ./weights/Qwen4-35B-A3B-FITQ-et4-dt6-cbroad \
  --drafter ./weights/Qwen4-35B-A3B-DFlash2-FITQ-8.00bpw-Morrowmake \
  --context 65536 --parallel 16

# 4. reproduce a table (attaches to the running server; asserts cached=0 on every request)
python3 benchmarks/pubbench_rel.py --url http://127.0.0.1:8080 --suite pub
```

`scripts/build.sh` checks out the patch base, applies `patches/tensorfold-qwen4-fitq-sm120.patch`, records
`git apply --check` output, and builds with the exact release flags. `scripts/serve.sh` prints the resolved
command before exec'ing it.

## Layout

```
patches/     TENSORFOLD_BASE_COMMIT, tensorfold-qwen4-fitq-sm120.patch
scripts/     build.sh, serve.sh, fetch.sh
benchmarks/  common.py + the release harnesses and gates
```

## Licence and credits

- **TensorFold** (engine): Apache License 2.0, `Copyright 2026 TensorFold contributors`; see [`LICENSE`](LICENSE),
  [`NOTICE`](NOTICE) and the third-party notices in `LICENSES/`.
- **FITQ format and converter**: [Morrowmake](https://github.com/Morrowmake/fitq) (spec CC BY 4.0; converter and
  reference decoders Apache-2.0).
- **DFlash2 drafter**: `Qwen4-35B-A3B-DFlash2-FITQ-8.00bpw-Morrowmake` (Morrowmake).
- **Qwen4-35B-A3B** weights: their own licence, shipped with the model pack; they are not redistributed here.
- **This recipe** (patch, scripts, harnesses): Apache License 2.0, `Copyright 2026 GPTware`.
