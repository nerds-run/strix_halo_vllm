# FINDING: cross-request state leakage on the Lemonade daily driver (baseline, 2026-12-17)

**Status: RESOLVED by the Lemonade v2026.50.10 upgrade (llama.cpp b12973,
TheRock ROCm 10.2.0), 2026-12-18 — 14 of 14 needle cases clean. See
[Resolution](#resolution). Do not roll Lemonade back to 11.9.0: that image
has the leak.**

**Stack:** Lemonade 11.9.0, llama.cpp b10707 (rocm-stable), TheRock ROCm 7.14,
Qwen3.8-27B-GGUF UD-Q4_K_XL (`qwen35`, hybrid: 49 of 65 layers recurrent),
`--spec-type draft-mtp --parallel 1 --ctx-checkpoints 8 --cache-ram 24576
--ctx-size 262144`, thinking on (the server default).

## What happens

A greedy needle-in-a-haystack retrieval (one sentence holding a code, in filler
text) fails at some prompt lengths. In the failing cases, the model's reasoning
**quotes text from earlier, unrelated requests** that is not in its prompt:

- the `validate_lemonade.py` filler sentence ("…an AMD Ryzen AI Max 395 … only
  sixteen of sixty-five layers carry a KV cache"), sent about an hour earlier;
- the known-answer question "How many letters are in the word 'inference'?",
  sent minutes earlier.

Even a PASSING case shows it. The 4K case's reasoning reads *"Potential issue:
previous user asked count letters and we answered 9. Now new question."*, but
there was no previous turn in that request.

| Prompt tokens | Thinking | Result |
|---:|---|---|
| 410–22708 | **off** (`enable_thinking:false`) | 10/10 PASS |
| 816, 1509, 2903, 4302, 5009 | on | PASS |
| 4027 | on | PASS, but the reasoning references a "previous user" |
| **5703 / 5717** | on | **FAIL**, reproduced 4 times. It reasons for 472–3000 tokens, says the code is "not mentioned", and quotes earlier requests. |
| 7972 | on | PASS |
| **31778** | on | **FAIL**. It runs out the 2048-token budget re-reading filler. |

- `cache_prompt: false` (server reports `cached_tokens: 0`) **still fails and
  still leaks**, so this is not prompt-cache prefix reuse alone.
- The first failure came right after short, unrelated prompts with no shared
  prefix, so it fails on a fresh prefill too.
- The per-request `speculative.n_max: 0` is ignored through Lemonade
  (`draft_n` is unchanged), so MTP cannot be ruled in or out from the client.

## What it means

The prompt alone does not determine the model's state: some recurrent state
from earlier sequences survives into new ones. Candidates, not yet separated:
1. recurrent-state checkpoint restore (`--ctx-checkpoints`) picking a
   checkpoint from another sequence;
2. MTP draft-rejection rollback restoring a stale state;
3. ggml-org/llama.cpp#27579 (`qwen35` output corrupt from about 4K tokens on
   gfx1151 HIP, closed without a fix). The Vulkan path was reported clean
   there.

On a shared box this is also a **privacy problem**: one user's content can
surface in another user's response.

## Repro

    python3 scripts/correctness_check.py --base-url http://HOST:13305/api/v1 \
      --model Qwen3.8-27B-GGUF --modes needle --needle-tokens 4000,5700,8000,32000

Results: `benchmark_results/baseline-2026-12/correctness-20261217-220657-lemonade-qwen38-needle.json` (gitignored; local to the operator box).
Known-answer (short prompts): 11/11 PASS (`benchmark_results/baseline-2026-12/correctness-20261217-215002-lemonade-qwen38.json`).

## Re-runs

| When | Stack change | Known-answer | Needle 4K / 5.7K / 8K / 32K | Leak in reasoning |
|---|---|---|---|---|
| 2026-12-17 baseline | — (kernel 7.1.8, fw 20260622) | 11/11 | PASS / FAIL / PASS / FAIL | yes |
| 2026-12-17 Phase 1 | F43 final: kernel 7.3.6, linux-firmware 20261124, podman 5.8.10 | 11/11 | PASS / FAIL / PASS / FAIL | yes (same quotes) |
| 2026-12-18 Phase 2 | Fedora 45: kernel 7.3.9, podman 6.2.1, same Lemonade 11.9.0 image | 11/11 | PASS / FAIL / PASS / FAIL | yes |
| 2026-12-18 Phase 3 | **Lemonade v2026.50.10**: llama.cpp b12973, ROCm 10.2.0, same weights and flags | 11/11 | **PASS / PASS / PASS / PASS** | **none** |
| 2026-12-18 Phase 3 sweep | same, 2K / 5.7K / 12K / 24K / 32K at depths 0.25 and 0.75 | 11/11 | 10/10 PASS | none |

Two OS changes (a kernel/firmware bump, then a release jump) neither cause
nor fix it, so the leak lives in the userspace inference stack.

## Resolution

The image bump changed llama.cpp (b10707 → b12973) and the ROCm runtime
(7.14 → 10.2.0) together, with weights, flags and OS held fixed, so the fix is
one of those two. Which one was not separated: the stack the bug lived on is
no longer the one deployed, and the gate this finding set is met.

What stays:
- `scripts/correctness_check.py --modes needle` is the regression test. Run it
  after every Lemonade or llama.cpp bump, with thinking on, and read the
  reasoning, not only the verdict: the leak showed in a PASSING case first.
- The rollback tag `localhost/pin/lemonade:11.9.0` still exists on the box for
  emergencies, but it carries this bug. Prefer rolling forward.
