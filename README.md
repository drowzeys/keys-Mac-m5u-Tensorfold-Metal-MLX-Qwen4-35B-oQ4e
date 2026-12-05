# Qwen4-35B-A3B (oQ4e-mtp, MLX) on an Apple Silicon Mac, with TensorFold's Metal engine

Serves [`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp) on one
Mac with the [TensorFold](https://github.com/ashhart/TensorFold) native Metal engine (Zig and Metal shaders, no
Python at run time), using the checkpoint's own MTP head as the draft source, behind an OpenAI-compatible API.

**Powered by [TensorFold](https://github.com/ashhart/TensorFold).** An optional mode runs the model as
[Looped Qwen4](#looped-qwen4-optional) (recurrent depth); it is off by default.

**This recipe is currently slower than [oMLX](https://github.com/jundot/omlx) on the same checkpoint.** oMLX 0.8.5
with Lightning MTP decodes about 1.4 to 1.5 times as fast and reads prompts about 2.7 to 3.5 times as fast (numbers
below). If speed is what you need today, use oMLX. This repository is for people who want this model on TensorFold's engine:
exact drafted output, several streams in one server, and a single static binary.

Upstream TensorFold (commit `c05d9ff3`) does not load this checkpoint on Metal: its Flash Next engine replays one
recorded shape (2560 wide, 48 layers). This repository carries ten patches that teach TensorFold's runtime-shaped
Qwen4 path routed experts, oMLX's mixed-width quantisation, the stored MTP head and the looped mode, plus a prebuilt
binary.

## Measured

Mac Studio, M5 Ultra, 256 GB, macOS 27.2.1. 65,536-token context, prompt cache off, thinking on. 600 generated
tokens per request, two passes, tok/s counted by the server after the first token. Measured 2026-12-05 with
`scripts/bench.py` on the v1.2 release binary, started by `scripts/serve.sh`.

| Request | **This recipe (MTP head)** | Same binary, drafts off | oMLX 0.8.5 Lightning MTP |
|---|---:|---:|---:|
| Rust function, greedy | **176.1–179.1** | 109.4–110.1 | 270 |
| Rust function, sampled | **150.8–153.0** | 104.5–104.6 | 216–218 |
| 300-word essay, greedy | **150.3–150.9** | 109.8–110.2 | 224 |
| 300-word essay, sampled | **140.9–155.1** | 104.3–104.4 | 193–215 |
| After a 2.3k-token prompt, greedy (300 tokens) | **169.6–175.1** | 107.6–107.7 | not measured |
| After a 15.3k-token prompt, greedy (300 tokens) | **173.2–179.2** | 106.5–106.7 | not measured |

"Sampled" is the model card's setting: temperature 1.0, top_p 0.95, top_k 20. The oMLX column is oMLX 0.8.5 serving
the same checkpoint with its Lightning MTP on a different machine (a 512 GB Mac), same two prompts and token
count; it is the faster existing option and is shown for that reason.

| | This recipe (MTP head) | oMLX 0.8.5 |
|---|---:|---:|
| Cold prefill, 2,321 prompt tokens | 2,879–3,006 tok/s | 8,047 (2.2k prompt) |
| Cold prefill, 15,269 prompt tokens | 2,867–2,919 tok/s | 10,237 (16.8k prompt) |
| First token, 2.3k / 15.3k prompt | 0.77–0.81 s / 5.24–5.33 s | not measured |

- The MTP head keeps 1.66–2.44 tokens per round on these prompts (2.17–2.25 on greedy code) and 50–67% of its drafts
  are accepted; oMLX reports 2.0–2.45 tokens per cycle. A round here costs about 12.4 ms (10.6 ms for the target's
  verify pass, about 0.9 ms for each pass of the draft head).
- "Drafts off" is the same server started with `--no-drafts`; it is the baseline the drafted replies are checked
  against, not a mode this recipe offers.
- Load takes 5–15 s with the files in the page cache; the server holds about 58 GiB resident with the MTP head.
- The two long prompts are Python standard-library sources, so their length depends on the Python that runs the
  benchmark (3.9.6 here).
- Raw rows are in [`results/`](results) (`bench-mtp-loop2.jsonl` and `bench-mtp-loop3.jsonl` are the looped rows); earlier releases' rows are in [`results/v1.1/`](results/v1.1) (with the
  v1.1 binary's rows from this session in `rerun-2026-12-05/`) and [`results/v1.0/`](results/v1.0).

### What was checked

On the v1.2 release binary itself, started through `scripts/serve.sh` from a fresh copy of this repository's files:

- **Drafted output equals plain output.** Greedy replies with the MTP head are token-for-token identical to
  drafts off on seven prompts with thinking on (code, maths, factual, translation, essay, a 2.2k-token and a
  16.8k-token summarisation), and on a second set of seven prompts with thinking and three without.
- **Concurrent equals solo** (four streams) and **resumed equals fresh** (a second chat turn answered from the
  prompt cache against the same turn computed from scratch), both with the MTP head.
- **v1.2 replies equal v1.1 replies.** With drafts off, the v1.2 binary gives the same tokens as the v1.1 binary on
  ten prompts (up to 200 tokens each): the speed changes alter no arithmetic.
- **The same gates with `--loop`** at depth 3 and depth 2 (see [Looped Qwen4](#looped-qwen4-optional)).
- The bundle runs after extraction to a fresh directory. Upstream at `c05d9ff3` plus these patches gives the source
  tree the release was built from (compared by git tree hash), and `scripts/build.sh` built the release binary.

On a build of the same source plus debug switches that are off by default:

- **Against oMLX:** teacher-forced on 64-token greedy replies of oMLX 0.8.5 for twelve prompts, the top token matches
  at 733 of 759 positions. `mlx-lm` (pull request 2141) on the same checkpoint scores 735 of 759 against the same
  replies, so the remaining differences are near-ties between implementations, not a fault of one of them.
- Four-stream shared rounds cost the same as in v1.1 (8 rows: 26.1 ms).

### What was not checked

- TensorFold's test suites (`zig build test`, `test-qwen4-host`, the Metal device tests) on the v1.2 source, and
  registration of the new kernels in its kernel-contract registry.
- Latency of one stream while another reads a long prompt (see Limits), and sampled replies token for token (the
  equality gates are greedy).
- Vision input (the engine is text-only for this model), contexts above 65,536 tokens, structured output
  (`libtfgrammar` is not in the bundle) and any Mac other than the one named above.
- oMLX on the same 256 GB machine: its numbers come from the 512 GB one.

## Quick start (prebuilt)

On the Mac (Apple Silicon, about 40 GB of free disk, 70 GB of free memory, the Hugging Face CLI `hf`):

```sh
git clone https://github.com/drowzeys/keys-Mac-m5u-Tensorfold-Metal-MLX-Qwen4-35B-oQ4e
cd keys-Mac-m5u-Tensorfold-Metal-MLX-Qwen4-35B-oQ4e
./oneshot.sh
```

That downloads the checkpoint (33 GiB) and three tokenizer files from
[`mlx-community/Qwen4-35B-A3B-6bit`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-6bit), installs the prebuilt
server from the
[`v1.2` release](https://github.com/drowzeys/keys-Mac-m5u-Tensorfold-Metal-MLX-Qwen4-35B-oQ4e/releases/tag/v1.2)
(10 MB, SHA-256 pinned in the script) and starts it on `http://127.0.0.1:8056/v1`.

```sh
curl http://127.0.0.1:8056/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Write a Rust function that reverses a linked list."}],
  "max_tokens": 600, "temperature": 1.0, "top_p": 0.95, "top_k": 20}'

python3 scripts/bench.py            # the benchmark behind the table
scripts/serve.sh stop
scripts/serve.sh start
```

`scripts/serve.sh` binds 127.0.0.1 and refuses to load when less than 70 GB of memory is available or the port is
taken. `PORT`, `CONTEXT`, `MODELS` and `MIN_FREE_GB` are environment overrides; extra `tensorfold-native serve`
flags can follow `start` (for example `--parallel 4`, or `--prompt-cache-gib 8` to keep prompt states between
turns). `"draft": false` in a request turns drafting off for that request.

## Build from source

```sh
./oneshot.sh --build        # or: scripts/build.sh
```

`scripts/build.sh` clones upstream TensorFold, checks out `c05d9ff3`, applies [`patches/`](patches) and runs
`zig build native` (Zig 0.17.0, about 5 minutes). It needs Xcode with the Metal Toolchain component, which installs
without sudo: `xcodebuild -downloadComponent MetalToolchain`. The patches add a path beside the existing engines;
other models were not re-tested on the patched build.

## What the patches do

1. **Routed checkpoints of any admitted shape.** TensorFold's runtime-shaped Qwen4 path gains routed experts beside
   its dense feed-forward (stock top-8 of 256 plus the shared expert), MLX 6-bit affine weights and the mlx-lm
   tensor layout, with projection kernels that read the stored weights as they are.
2. **DFlash2 drafter support.** Not used by this recipe since the MTP-head-only update (see Changes); the patch
   stays because the later ones are written on top of it.
3. **oMLX's mixed-width checkpoints and the MTP head.** 4-, 6- and 8-bit recipes per module, the sharded n-gram
   table, and the checkpoint's stored draft head: it is fed each next token's embedding and the four residual
   streams, chains its drafts on its own output, and takes back the rows the target verified. Verification is exact,
   so a draft can change speed but never the reply.
4. **Prompt windows of 512 rows.** Prompt passes use TensorFold's tensor-unit kernels: projections on its lane
   kernels, routed experts sorted by expert so each expert's weights are read once per window, recurrent layers in
   chained sub-calls that keep only the window's last state, and the draft head's history written from keys alone.
   This took cold prefill from about 540 to about 2,500 tok/s.
5. **Verify rows share one walk of the weights.** A round's two to four rows read each stored projection row once,
   so an extra verified row costs about 1.1 ms instead of 2.2 and the depth rule drafts further.
6. **Prompt windows of 2,048 rows**, which fill the expert tiles: about 2,800 tok/s.
7. **Same-input projections in one dispatch.** A decoded row spent about a third of its GPU time on the fixed cost
   of some 1,200 small dispatches (1,200 extra empty ones add 3.2 ms to a 9.1 ms row). The recurrent and attention
   layers' input projections, the shared expert's three projections and a hyper-connection's mix-down with its block
   injection now take one dispatch each, with the arithmetic of the single kernels, so tokens are unchanged.
8. **Fused projections only for rounds of up to four rows.** In wider shared rounds the fused kernel measured slower
   (8 rows: 31.5 ms against 26.1 ms), so those keep the single dispatches.
9. **A prompt window reaches the GPU in parts**, committed after layers 1, 2, 4, 8, 16 and 32, so the GPU starts
   while the host encodes the rest: 2 to 3% on cold prefill.
10. **`--loop`: Looped Qwen4.** The recurrent-depth mode described below.

## Looped Qwen4 (optional)

```sh
./oneshot.sh --loop                         # also fetches the adapter (two 23 MB bundles) and starts at depth 3
scripts/serve.sh start --loop               # depth 3
scripts/serve.sh start --loop --loop-depth 2
```

**What it is.** [Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) by Jason Titus
is a small adapter (MIT) that runs the model's middle 16 layers (12 to 27) two or three times with the same frozen
weights, while layers 0 to 11 and 28 to 39 run once. Each further pass has its own attention, indexer and recurrent
caches. Between passes, trained low-rank bridges rewrite the model's four residual streams: an entry bridge that
starts the pass from the state the middle layers first received plus a little of what they last produced, and a
mixer before layers 15, 19, 23 and 27. The base weights are untouched and the adapter holds no LoRA. Depth 3 runs 72
layer evaluations a token instead of 40, depth 2 runs 56.

**What its author reports** (his measurements, on `Qwen4-35B-A3B-FP8` under vLLM, from the
[adapter's model card](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)): at depth 3, an average of
81.1% against 75.4% over eight benchmark suites (681 problems), with LiveCodeBench v6 at 66.7% against 48.3%
(60 problems); and a validation loss of 0.1545 nats per token against 0.1621.

**What was measured here, on the 4-bit oQ4e weights.** No task benchmark was run. The check was the average
loss (negative log-likelihood, nats per token; lower is better) of the served engine on text it did not write, the
same token positions at every depth:

| Held-out text | Tokens | Stock | Depth 2 | Depth 3 |
|---|---:|---:|---:|---:|
| The stock 6-bit model's own greedy replies (twelve prompts) | 768 | 0.2345 | 0.2367 | 0.2290 |
| 45 GSM8K reasoning replies written by another Qwen model | 14,986 | 0.5428 | 0.5439 | 0.5425 |
| Human-written Python (the head of CPython's `heapq.py`) | 2,913 | 0.2959 | 0.3026 | 0.2986 |
| All | 18,667 | 0.4916 | 0.4936 | 0.4915 |

**In plain words: on these weights the loop made no measurable difference to this loss.** Depth 3 is level with stock
overall (lower on one small set, level or slightly higher on the others) and depth 2 is slightly higher. The MLX
reference implementation of the same adapter on the same weights gives the same picture (stock / depth 2 / depth 3:
0.2388 / 0.2326 / 0.2263, 0.5414 / 0.5408 / 0.5416 and 0.2970 / 0.3069 / 0.2976 on the three sets), and two
numerically different but correct evaluations of the adapter differ from each other by about 0.005 on the small set,
as much as the differences between depths there. The author's validation gain was not reproduced on this text;
whether his benchmark gains carry over to 4-bit weights was not tested. This recipe makes no claim of a quality gain.

**What it costs** (v1.2 release binary, `scripts/bench.py`, two passes; "drafts off" rows from a build of the same
source):

| | Stock | Depth 2 | Depth 3 |
|---|---:|---:|---:|
| Rust function, greedy, MTP head | 176.1–179.1 | 123.0–123.4 | 103.3–103.8 |
| Rust function, sampled, MTP head | 150.8–153.0 | 112.9–117.2 | 90.4–90.7 |
| Essay, greedy, MTP head | 150.3–150.9 | 117.4–118.0 | 92.0–93.0 |
| Essay, sampled, MTP head | 140.9–155.1 | 106.3–111.8 | 87.2–91.3 |
| Rust function, greedy, drafts off | 109.4–110.1 | 77.8–78.1 | 59.2–59.3 |
| Cold prefill, 2,321 prompt tokens | 2,879–3,006 | 2,062–2,127 | 1,601–1,628 |
| Cold prefill, 15,269 prompt tokens | 2,867–2,919 | 2,039–2,065 | 1,570–1,586 |
| MTP drafts accepted, greedy Rust | 67% | 56% | 61% |
| Tokens per round, greedy Rust | 2.17–2.25 | 2.21–2.22 | 2.38 |
| Layer evaluations a token | 40 | 56 | 72 |
| Stream state at 65,536 context (computed) | 2.5 GiB | 3.5 GiB | 4.5 GiB |

- Without drafts a token costs 1.41 times stock at depth 2 and 1.86 times at depth 3, against 1.40 and 1.80 by layer
  count: the bridges add about 3%, and further passes use the same kernels, prompt windows and fused projections.
- The MTP head was not trained on looped states. It still drafts usefully: see the acceptance row.
- Resident memory after load was 55.5 GB at every depth and 59.3 GB after a 16.8k-token prompt; the adapter itself is
  23 MB. A stream's caches are allocated at load and grow with depth as in the last row.

**What was checked with the loop on**, at depth 2 and depth 3:

- On the v1.2 release binary: drafted equals drafts off (seven prompts with thinking including the two long ones,
  seven more with thinking and three without), concurrent equals solo (four streams), resumed equals fresh.
- On a build of the same source with debug switches: `--loop-depth 1` gives the stock tokens; an adapter whose gates
  are set to do nothing gives the stock tokens at depth 2 and 3 (so each pass's caches, rollback and prompt states are
  right); the bridges' outputs equal the reference's numpy arithmetic bit for bit on 99.4–99.8% of values and within
  one BF16 step on 99.95% or more; and teacher-forced on the reference's greedy replies the top token matches at
  737 of 759 positions (depth 2) and 733 of 759 (depth 3), the level at which two correct implementations of this
  model agree.

**Limits of the looped mode.**

- LoopCD (the adapter's optional inference-time contrast between passes) is not implemented; a bundle that asks for
  it is refused, and the published bundles have it off.
- Refused rather than half-run: a bundle with LoRA tensors or any tensor the engine does not use, layer-tap mixers,
  the `sushi_compat` export, and `--loop` together with `--drafter`.
- `scripts/serve.sh` offers the two trained depths, each with its own bundle (`mlx/default_t3`, `mlx/default_t2`).
- A prompt state kept by the prompt cache belongs to the depth that made it; the cache lives in the server's memory
  only, so there is nothing to mix up across restarts.

## Limits

- **A prompt window holds the GPU for about 0.7 s** (it is sent in six parts, but nothing else is scheduled between
  them). While one stream reads a long prompt, another stream's decode and a cancel wait that long. Latency with
  several streams was not measured.
- **Where the time goes.** A decoded row reads 2.7 GiB of weights in about 9 ms of GPU time; what bounds it is the
  fixed cost of several hundred small dispatches as much as the reads. In a 2,048-row prompt window the routed
  experts take about a third of the GPU time, the other projections 29% and attention 21%. A pass of the draft head
  is 0.84 ms of GPU work, mostly its read of the 394 MiB output head, so moving its chain to the GPU would not help.

- **The MTP head's history is not saved with a prompt state.** After a resume from the prompt cache the head starts
  its history at the resume point, so the first drafts after a resume are accepted less often. The reply is
  unaffected. The effect was not quantified.
- **Tokenizer files come from another repository.** The oQ4e-mtp repository ships its tokenizer as Python code; the
  server reads `tokenizer.json`, `tokenizer_config.json` and `chat_template.jinja` from the 6-bit MLX conversion of
  the same model.
- Loading keeps a second copy of the non-expert weights in the layout the prompt kernels read, which is why the
  server holds about 58 GiB for a 33 GiB checkpoint.
- Text only. No expert pruning, no routing change and no requantisation of the weights.
- Measured on one machine: Mac Studio, M5 Ultra, 256 GB, macOS 27.2.1 (Xcode 27.2). The prompt kernels need the
  GPU's tensor units; other Apple Silicon generations were not tried.

## Changes

- **v1.2 (2026-12-05):** faster decode (patches 7 and 8), prompt windows sent in parts (patch 9) and the optional
  looped mode (patch 10, `--loop`). The v1.1 and v1.2 release binaries, same machine, same session:

  | | v1.1 | v1.2 |
  |---|---:|---:|
  | Rust function, greedy, MTP head | 163.4–164.9 | 176.1–179.1 |
  | Rust function, sampled, MTP head | 137.8–139.1 | 150.8–153.0 |
  | Essay, greedy, MTP head | 134.0–135.9 | 150.3–150.9 |
  | Essay, sampled, MTP head | 125.1–139.5 | 140.9–155.1 |
  | Rust function, greedy, drafts off | 102.9–103.7 | 109.4–110.1 |
  | Cold prefill, 2,321 prompt tokens | 2,810–2,932 | 2,879–3,006 |
  | Cold prefill, 15,269 prompt tokens | 2,807–2,854 | 2,867–2,919 |

  The v1.1 column is higher than the figures published with v1.1 (151–157 on greedy Rust): the same binary ran
  faster in this session, which is why both were measured together. Tried and dropped: one dispatch for a
  hyper-connection's mix-up projection and its mix, with the activations folded into the projection (exact, no
  gain). Not built: the draft head's chain on the GPU (at most 0.1 ms of a 12.4 ms round).
- **MTP head only (2026-12-04, scripts and README; the v1.1 binary is unchanged):** the `--dflash2` and `--plain`
  start modes are gone. On this Mac the DFlash2 drafter decoded at 82–135 tok/s and the server without drafts at
  98–103, against 118–157 with the MTP head, and DFlash2's first long prompt after a load read at half speed. The
  binary still accepts `--drafter DIR` and `--no-drafts` after `scripts/serve.sh start` for anyone who wants them;
  the DFlash2 rows remain in the repository's history.
- **v1.1:** verify rows share one walk of the weights, and prompt windows grow from 512 to 2,048 rows. All gates
  were re-run on the v1.1 binary, with DFlash2 added to drafted-equals-plain.
- **v1.0:** first release. MTP head 137–144 tok/s on greedy Rust and 110–116 on the greedy essay; cold prefill about
  2,450–2,550 tok/s.

## Credits

- [TensorFold](https://github.com/ashhart/TensorFold) by Ash Hart and contributors (Apache-2.0): the engine, its
  Qwen4 family, lane and tensor-unit kernels, draft runtime and server. This repository is an independent recipe and
  is not part of TensorFold.
- [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) by the Qwen team (Apache-2.0).
- [mlx-community](https://huggingface.co/mlx-community) for
  [Qwen4-35B-A3B-oQ4e-mtp](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp) (Apache-2.0), the checkpoint
  served here, and [Qwen4-35B-A3B-6bit](https://huggingface.co/mlx-community/Qwen4-35B-A3B-6bit) (Apache-2.0), whose
  tokenizer files are used and which was the first reference for correctness.
- [oMLX](https://github.com/jundot/omlx) by jundot and contributors (Apache-2.0): the oQ quantisation behind the
  checkpoint, the Lightning MTP source that was read to learn how the draft head is driven, and the reference
  replies used in the correctness check. No oMLX code is included.
- [mlx-lm](https://github.com/ml-explore/mlx-lm) by Apple (MIT), with pull request 2141 ("Add image input to Qwen4
  MoE") for this model family: the independent reference implementation.
- [loopedqwen-next](https://github.com/jasontitus/loopedqwen-next) and
  [loopedqwen](https://github.com/jasontitus/loopedqwen) by Jason Titus (MIT), and his
  [Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) adapter (MIT). The looped mode
  implements the bridge arithmetic of `src/looped_qwen_next/mlx_sidecar.py` (`apply_workspace_entry`, `apply_mixer`),
  the pass order of `mlx_flash/looped_qwen38_flash.py`, the gate folding of `scripts/export_mlx_serve_loop.py` and the
  `delta_rms_match` description in `docs/SUSHI_QWEN4_35B.md`; `mlx_sidecar.py` itself, run unmodified, produced the
  reference outputs. No code from these repositories is included and the adapter is downloaded, not redistributed.
- Held-out text for the loss check: 45 GSM8K replies from `runs/gate4/verified_base_xhigh_n45/gsm8k_cot.jsonl` in
  loopedqwen (MIT) with their questions from [GSM8K](https://github.com/openai/grade-school-math) (MIT); the head of
  `heapq.py` from [CPython](https://github.com/python/cpython) 3.11 (PSF licence); and greedy replies of
  mlx-community's 6-bit conversion. None of this text is in the repository.
- [RadixArk](https://huggingface.co/RadixArk) for the
  [DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), trained with
  [SpecForge](https://github.com/sgl-project/SpecForge) (MIT) for [SGLang](https://github.com/sgl-project/sglang)
  (Apache-2.0). Patch 2 was written and measured against it; this recipe no longer downloads or uses it, and it was
  never redistributed here. Its model card states no licence at the time of writing. The SGLang fork the card names
  was not reachable, so nothing was read from it.

Licence: Apache-2.0 (see `LICENSE`, `NOTICE` and `THIRD_PARTY_NOTICES.md`). The model weights are not redistributed
here and keep their own licences. Questions and reports: please use this repository's Issues.
