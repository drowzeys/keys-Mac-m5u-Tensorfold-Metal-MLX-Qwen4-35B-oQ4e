# Qwen4-35B-A3B (oQ4e-mtp, MLX) on an Apple Silicon Mac, with TensorFold's Metal engine

Serves [`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp) on one
Mac with the [TensorFold](https://github.com/ashhart/TensorFold) native Metal engine (Zig and Metal shaders, no
Python at run time), using the checkpoint's own MTP head as the draft source, behind an OpenAI-compatible API.

**This recipe is currently slower than [oMLX](https://github.com/jundot/omlx) on the same checkpoint.** oMLX 0.8.5
with Lightning MTP decodes about twice as fast and reads prompts three to four times as fast (numbers below). If
speed is what you need today, use oMLX. This repository is for people who want this model on TensorFold's engine:
exact drafted output, several streams in one server, and a single static binary.

Upstream TensorFold (commit `c05d9ff3`) does not load this checkpoint on Metal: its Flash Next engine replays one
recorded shape (2560 wide, 48 layers). This repository carries four patches that teach TensorFold's runtime-shaped
Qwen4 path routed experts, oMLX's mixed-width quantisation, the stored MTP head and a DFlash2 drafter, plus a
prebuilt binary.

## Measured

Mac Studio, M5 Ultra, 256 GB, macOS 27.2.1. 65,536-token context, prompt cache off, thinking on. 600 generated
tokens per request, two passes, tok/s counted by the server after the first token. Measured 2026-12-04 with
`scripts/bench.py` on the released binary; every number in the first three columns is from that one run.

| Request | Plain | **MTP head (default)** | DFlash2 | oMLX 0.8.5 Lightning MTP |
|---|---:|---:|---:|---:|
| Rust function, greedy | 103.0–103.8 | **137.3–144.3** | 80.3–115.1 | 270 |
| Rust function, sampled | 98.5–98.7 | **106.7–118.9** | 82.9–84.9 | 216–218 |
| 300-word essay, greedy | 103.3–103.6 | **109.8–116.4** | 81.4–94.3 | 224 |
| 300-word essay, sampled | 98.4 | **96.5–105.5** | 81.2–98.3 | 193–215 |
| After a 2.3k-token prompt, greedy (300 tokens) | 97.0–97.8 | **133.4–137.5** | 102.4–107.0 | not measured |
| After a 15.3k-token prompt, greedy (300 tokens) | 97.6–100.1 | **127.1–129.8** | 101.6–110.0 | not measured |

"Sampled" is the model card's setting: temperature 1.0, top_p 0.95, top_k 20. The oMLX column is oMLX 0.8.5 serving
the same checkpoint with its Lightning MTP on a different machine (a 512 GB Mac), same two prompts and token
count; it is the faster existing option and is shown for that reason.

| | Plain | MTP head | DFlash2 | oMLX 0.8.5 |
|---|---:|---:|---:|---:|
| Cold prefill, 2,324 prompt tokens | 2,480–2,592 tok/s | 2,437–2,550 | 705–2,398 | 8,047 (2.2k prompt) |
| Cold prefill, 15,275 prompt tokens | 2,513–2,557 tok/s | 2,468–2,511 | 1,325–2,516 | 10,237 (16.8k prompt) |
| First token, 2.3k / 15.3k prompt | 0.9 s / 6.0–6.1 s | 0.9–1.0 s / 6.1–6.2 s | 1.0–3.3 s / 6.1–11.5 s | not measured |

- The MTP head keeps 1.15–2.48 tokens per round on these prompts (2.0–2.1 on greedy code); oMLX reports 2.0–2.45
  tokens per cycle. A round here costs about 15 ms against roughly 8 ms there, which is most of the decode gap.
- With DFlash2 the first long prompt after a load was about half as fast as the second (the low ends above).
- Load takes 4–7 s with the files in the page cache; the server holds about 58 GiB resident with the MTP head.
- The two long prompts are Python standard-library sources, so their length depends on the Python that runs the
  benchmark (3.9.6 here).
- Raw rows are in [`results/`](results).

### What was checked

On a build of the same source as the release binary (the release commit plus debug switches that are off by
default):

- **Drafted output equals plain output.** Greedy replies with the MTP head are token-for-token identical to
  `--no-drafts` on seven prompts with thinking on (code, maths, factual, translation, essay, a 2.2k-token and a
  16.8k-token summarisation) and on three short prompts without thinking.
- **Concurrent equals solo** (four streams) and **resumed equals fresh** (a second chat turn answered from the
  prompt cache against the same turn computed from scratch).
- **Against oMLX:** teacher-forced on 64-token greedy replies of oMLX 0.8.5 for twelve prompts, the top token matches
  at 733 of 759 positions. `mlx-lm` (pull request 2141) on the same checkpoint scores 735 of 759 against the same
  replies, so the remaining differences are near-ties between implementations, not a fault of one of them.
- TensorFold's `test-qwen4-host` step passes on the release commit.
- The release bundle runs after extraction to a fresh directory, and a fresh clone of upstream with these patches
  builds and serves through `scripts/build.sh`, `scripts/serve.sh` and `scripts/bench.py`.

### What was not checked

- TensorFold's full `zig build test` suite, its Metal device tests, and registration of the new kernels in its
  kernel-contract registry. Only `test-qwen4-host` was run.
- The three gates above with the DFlash2 drafter on this checkpoint (an earlier build passed drafted-equals-plain
  with DFlash2 on the 6-bit conversion of the model).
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
[`v1.0` release](https://github.com/drowzeys/keys-Mac-m5u-Tensorfold-Metal-MLX-Qwen4-35B-oQ4e/releases/tag/v1.0)
(10 MB, SHA-256 pinned in the script) and starts it on `http://127.0.0.1:8056/v1`.

```sh
curl http://127.0.0.1:8056/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Write a Rust function that reverses a linked list."}],
  "max_tokens": 600, "temperature": 1.0, "top_p": 0.95, "top_k": 20}'

python3 scripts/bench.py            # the benchmark behind the table
scripts/serve.sh stop
scripts/serve.sh start              # the checkpoint's MTP head (default)
scripts/serve.sh start --plain      # no drafts
./oneshot.sh --dflash2 --no-start   # fetch the DFlash2 drafter (0.75 GiB), then:
scripts/serve.sh start --dflash2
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
2. **DFlash2.** The target records the hidden states the drafter reads, the drafter borrows the target's embedding
   and output head, and its block is causal, as trained.
3. **oMLX's mixed-width checkpoints and the MTP head.** 4-, 6- and 8-bit recipes per module, the sharded n-gram
   table, and the checkpoint's stored draft head: it is fed each next token's embedding and the four residual
   streams, chains its drafts on its own output, and takes back the rows the target verified. Verification is exact,
   so a draft can change speed but never the reply.
4. **Prompt windows of 512 rows.** Prompt passes use TensorFold's tensor-unit kernels: projections on its lane
   kernels, routed experts sorted by expert so each expert's weights are read once per window, recurrent layers in
   chained sub-calls that keep only the window's last state, and the draft head's history written from keys alone.
   This took cold prefill from about 540 to about 2,500 tok/s.

Settled by measurement, not from reference source: the input DFlash2 reads (the state after a layer as the next
layer's attention reads it).

## Limits

- **The MTP head's history is not saved with a prompt state.** After a resume from the prompt cache the head starts
  its history at the resume point, so the first drafts after a resume are accepted less often. The reply is
  unaffected. The effect was not quantified.
- **One draft source at a time:** the MTP head or DFlash2, chosen at start.
- **Tokenizer files come from another repository.** The oQ4e-mtp repository ships its tokenizer as Python code; the
  server reads `tokenizer.json`, `tokenizer_config.json` and `chat_template.jinja` from the 6-bit MLX conversion of
  the same model.
- Loading keeps a second copy of the non-expert weights in the layout the prompt kernels read, which is why the
  server holds about 58 GiB for a 33 GiB checkpoint.
- Text only. No expert pruning, no routing change and no requantisation of the weights.
- Measured on one machine: Mac Studio, M5 Ultra, 256 GB, macOS 27.2.1 (Xcode 27.2). The prompt kernels need the
  GPU's tensor units; other Apple Silicon generations were not tried.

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
- [RadixArk](https://huggingface.co/RadixArk) for the
  [DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), trained with
  [SpecForge](https://github.com/sgl-project/SpecForge) (MIT) for [SGLang](https://github.com/sgl-project/sglang)
  (Apache-2.0). Its model card states no licence at the time of writing; it is downloaded from its own repository
  and not redistributed here. The SGLang fork the card names was not reachable, so nothing was read from it.

Licence: Apache-2.0 (see `LICENSE`, `NOTICE` and `THIRD_PARTY_NOTICES.md`). The model weights are not redistributed
here and keep their own licences. Questions and reports: please use this repository's Issues.
