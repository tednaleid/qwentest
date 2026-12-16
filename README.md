# qwentest: local Qwen / Gemma / Inkling + pi coding agent

Run one of five local models via `llama.cpp` and use it as the backing model for the [pi coding agent](https://pi.dev):

| `serve` name | Model | Shape |
|---|---|---|
| `qwen-moe` | [`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) | MoE, 35B total / 3B active. Fast generalist. |
| `qwen-dense` | [`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) | Dense 27B. Slower per token, positioned by Qwen for agentic coding. |
| `qwen4` | [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | MoE, 35B total / 3B active, plus a 20B n-gram embedding table and an MTP head. The default. See below. |
| `gemma` | [`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) | MoE, 26B total / 4B active. |
| `inkling` | [`ggml-org/Inkling-2-Mini-GGUF`](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF) | Looped MoE, 26B total / 3.4B active. Needs a source build of llama.cpp, see below. |

Target: Apple Silicon Mac with ≥36GB RAM. Developed on M1 Ultra / 64GB; the `m` profile below also supports 32–36GB boxes (e.g. M4 MacBook Pro).

## Requirements

- Homebrew
- [bun](https://bun.sh) (for installing `pi`) and Node ≥ 22.19 (pi runs on it)
- [just](https://github.com/casey/just) (recipe runner)
- [jq](https://jqlang.github.io/jq/) (used by `serve` to merge pi settings)
- ~17–30GB free disk per model/quant for the weights

## Quickstart

```sh
just setup                       # once per machine: installs llama.cpp and pi
just install                     # once per machine: puts `lpi` in ~/.local/bin

lpi inkling                      # from any directory: start the server if needed, then run pi
```

See [`lpi`](#lpi) for details. The server and pi can also be run separately:

```sh
just serve                       # qwen4 on a 64GB Mac (default: model=qwen4, profile=xl, 128K ctx)
# or
just serve qwen-moe              # Qwen3.6-35B-A3B MoE
# or
just serve qwen-dense            # Qwen3.8-27B dense
# or
just serve qwen-dense m          # 32–36GB Mac (profile=m, smaller quant + 64K ctx)
# or
just serve gemma                 # Gemma 4 26B-A4B MoE
# or
just build-llama-inkling         # once per machine, see "Inkling 2 Mini"
just serve inkling               # Inkling 2 Mini

# in a second terminal:
just verify                      # curl the local endpoint
just pi                          # launch the agent against the configured model
```

`just` with no arguments lists all recipes. The first `serve` run for each model + quant combo downloads the weights.

## `lpi`

`lpi` ("local pi") runs pi in the current directory against the local server, starting the server first when none is running.

```sh
lpi                              # use the running server, or start qwen4
lpi inkling                      # make sure Inkling is the model being served
lpi qwen-dense -p "explain x"    # arguments after the model name go to pi
lpi stop                         # stop the server
lpi --help                       # usage
```

- If a different model is loaded than the one named, `lpi` stops it and starts the named one.
- The server keeps running after pi exits, so the next `lpi` starts in a few seconds. `lpi` prints a reminder on exit; `lpi stop` (or `just stop`) frees the memory.
- The profile is `xl` on machines with 48GB of RAM or more and `m` otherwise. Set `LPI_PROFILE=m` or `LPI_PROFILE=xl` to override.
- Server output goes to `~/.cache/qwentest/llama-server.log`. While the server loads, `lpi` shows the newest log line, including download progress on a first run.

## Profiles

The profile sets the context size and picks each model's quant:

| Model | `xl` (64GB box, 128K ctx) | `m` (32–36GB box, 64K ctx) |
|---|---|---|
| `qwen-moe` | `Q5_K_XL` | `Q4_K_M` |
| `qwen-dense` | `UD-Q6_K` (22GB) | `UD-Q4_K_M` (17GB) |
| `qwen4` | `UD-Q4_K_XL` (36GB, 12GB of it engram) | `UD-Q3_K_XL` (31GB, 12GB of it engram) |
| `gemma` | `Q5_K_XL` | `Q4_K_M` |
| `inkling` | `Q8_0` (28GB) | `IQ4_NL` (18GB) |

Resident memory on the M1 Ultra with the `xl` profile, shortly after load: `qwen4` ~23–26GB, `qwen-dense` ~26GB, `inkling` ~25GB, `qwen-moe` ~27–34GB. Memory grows as the context fills.

Speed on the M1 Ultra with `xl`, generating from a short prompt and prefilling a 14.5K-token prompt. `qwen-moe` and `qwen4` ran on Homebrew's llama.cpp 1.2.0, `inkling` on its source build:

| Model | Generation | Prefill |
|---|---|---|
| `qwen-moe` | ~70 tokens/sec | ~1,000 tokens/sec |
| `qwen4` | ~60 tokens/sec (~52 without MTP) | ~750 tokens/sec |
| `inkling` | ~22 tokens/sec | ~200 tokens/sec |
| `qwen-dense` | ~16 tokens/sec | |

## Qwen4-35B-A3B

Support is in llama.cpp from [ggml-org/llama.cpp#33626](https://github.com/ggml-org/llama.cpp/pull/33626), which Homebrew's llama.cpp 1.2.0 includes.

Each Unsloth quant is two shards: the main weights and the "engram", a 10M-entry n-gram embedding table (`per_layer_token_embd`). `serve` passes `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`, so engram rows are read from disk as they are needed and most of the table never becomes resident. Moving the table onto the GPU made no speed difference on the M1 Ultra.

The model has a built-in multi-token prediction (MTP) head. `serve` enables it with `--spec-type draft-mtp --spec-draft-n-max 2`, which raised generation from ~52 to ~60 tokens/sec with ~62% of drafts accepted, at a small prefill cost.

Flash attention for the sparse-attention layers runs on the CPU under Metal (`resolve_fused_ops: ... Flash Attention over K/V rows is assigned to device CPU` in the log). Turning flash attention off was faster at short context but dropped to ~40 tokens/sec at 14.5K tokens of context, so it stays on.

Qwen4's chat template accepts reasoning efforts `xhigh`, `high`, `low` and `off`, and rejects others. In pi, `Shift+Tab` and `/thinking` offer `off`, `low`, `high` and `xhigh` for this model; `minimal` and `medium` are hidden. It starts at `high`, the model's own default. At `off`, pi switches to the model's recommended non-thinking sampling (temp 0.7, top-p 0.8, presence penalty 1.5) through `samplingParamsByThinkingLevel` in `config/models.json`.

## Inkling 2 Mini

Inkling 2 Mini support was merged into llama.cpp in [ggml-org/llama.cpp#32694](https://github.com/ggml-org/llama.cpp/pull/32694). Homebrew's llama.cpp 1.2.0 (build 13368) includes the merge and loads the model, but generates at ~9 tokens/sec and prefills at ~100 tokens/sec on the M1 Ultra, against ~22 and ~200 for a build of the merge commit. With `-lv 4`, its log shows `sched_reserve: graph: ... splits = 98` for Inkling, against `splits = 2` on the merge commit: part of the newer Inkling graph runs on the CPU under Metal. A source build of v1.2.0 behaves the same way, so the slowdown comes from llama.cpp rather than the Homebrew packaging. [`docs/inkling-metal-regression.md`](docs/inkling-metal-regression.md) has the commit that caused it and why.

`just build-llama-inkling` installs `cmake`, clones llama.cpp into `~/.cache/qwentest/llama.cpp-inkling` (outside this Dropbox-synced repo), checks out the merge commit, and builds `llama-server` with Metal. `just serve inkling` uses that binary; the other models use Homebrew's.

The GGUFs come from `ggml-org` because their metadata matches what upstream llama.cpp loads. The top-level files in `unsloth/Inkling-2-Mini-GGUF` use a different layout that upstream rejects (`key not found in model` / `tensor 'blk.24.attn_q.weight' not found`).

### Reasoning effort

Inkling reasons by default and cannot fully turn reasoning off. Its model card warns it can get stuck in long reasoning loops; pi's `maxTokens` (8192) caps each response.

pi's thinking level controls Inkling's `reasoning_effort` per request, as it does for Qwen4: `Shift+Tab` cycles the level, `/thinking` picks one, and `pi --thinking low` sets it at startup. Inkling starts at `high`, the model's own default, through `modelThinkingLevels` in `config/settings.json`. `qwen-moe`, `qwen-dense` and `gemma` ignore pi's thinking level and use the effort set by `serve`.

### Removing the source build

The source build is only needed while Homebrew's llama.cpp runs Inkling slowly. To check after `just update`, start Homebrew's server on Inkling with verbose logging and look at the graph split count:

```sh
llama-server -hf ggml-org/Inkling-2-Mini-GGUF:Q8_0 -lv 4 -fa on --port 8081 2>&1 | grep 'sched_reserve: graph'
```

Stop it with Ctrl-C once the line prints. A split count in the single digits (the merge commit has 2) means the regression is fixed. Then:

1. In the `justfile`, delete the `build-llama-inkling` recipe, the `inkling_llama_dir` and `inkling_llama_commit` variables, and the `SERVER=` override with its existence check in the `inkling` case of `serve`.
2. Run `just serve inkling` and `just verify` to confirm the Homebrew binary loads the model, and check generation speed is near ~22 tokens/sec.
3. Delete `~/.cache/qwentest/llama.cpp-inkling` on each machine that built it.
4. In this README, drop `just build-llama-inkling` from the Quickstart and the build paragraphs from this section.

Separately, if `unsloth/Inkling-2-Mini-GGUF` republishes its top-level files in the upstream layout, the `inkling` entry in the `hf-repo` recipe and its quants can move to Unsloth's `UD-` quants to match the Qwen models.

## What `serve` does

1. Copies `config/models.json` to `~/.pi/agent/models.json`.
2. Merges `config/settings.json` into `~/.pi/agent/settings.json`, setting `defaultModel` to match the selected model. The prior settings file is backed up to `settings.json.bak.<timestamp>` first.
3. Starts `llama-server` at `http://127.0.0.1:8080/v1` with the selected model and profile.

`serve` installs nothing: `just setup` installs llama.cpp and pi, and `just update` upgrades both.

Common server flags: Flash Attention on, Q8 KV cache, `--jinja --reasoning-format deepseek` so thinking output is routed to `reasoning_content`. Each model's vision projector is downloaded and loaded with it, so pi can attach images (`pi @screenshot.png "..."`).

Sampling follows each model's recommended defaults:

| Model | Sampling | Reasoning |
|---|---|---|
| `qwen-moe` | temp 0.6, top-p 0.95, top-k 20 | template default |
| `qwen-dense` | temp 1.0, top-p 0.95, top-k 20 | `--reasoning-effort medium` (the template default is `xhigh`) |
| `qwen4` | temp 1.0, top-p 0.95, top-k 20, min-p 0.0 | pi's thinking level, starting at `high` |
| `gemma` | temp 1.0, top-p 0.95, top-k 64 | template default |
| `inkling` | temp 1.0, top-p 1.0, top-k 0, min-p 0.0 | pi's thinking level, starting at `high` |

After `serve` runs, plain `pi` (no flags) uses whichever local model you last started.

## Files

- `justfile`: `setup` / `install` / `serve` / `stop` / `verify` / `pi` / `update` / `build-llama-inkling` / `clean-cache`
- `bin/lpi`: launcher that starts the server if needed and runs pi
- `config/models.json`: pi provider config exposing `qwen-moe-local`, `qwen-dense-local`, `qwen4-local`, `gemma-local`, `inkling-local` (each is the `serve` name plus `-local`)
- `config/settings.json`: pi default provider/thinking level (merged into `~/.pi/agent/settings.json`)
- `docs/spec/qwen3.6-local-setup.md`: the original April 2026 design and rationale
- `docs/inkling-metal-regression.md`: why Inkling needs the pinned source build, and how to tell when it no longer does

## Notes

- No `HF_TOKEN` is required; all five models are public.
- Weights are cached under `~/.cache/huggingface/hub/models--<org>--<repo>/`. Subsequent `just serve` runs reuse the cache. Different profiles (`xl` vs `m`) download different GGUF files inside the same model directory.
- If `llama-server` errors with an unknown architecture for a Qwen or Gemma model, run `just update`.
- Stop a server started with `just serve` using Ctrl-C, or `just stop` from another terminal.
- `just clean-cache <model>` removes only that model's weights; other HuggingFace models are left intact.
- The `m` profile and `gemma` have not been run since the move to pi 1.x and llama.cpp 1.0.0. `qwen4` has not been run with the `m` profile.
