# Inkling 2 Mini runs its flash attention on the CPU under Metal

This is why `just serve inkling` uses a source build of llama.cpp pinned to `29b52d398` instead of Homebrew's llama.cpp.

## Status

- Found December 16, 2026, on llama.cpp 1.2.0 (build 13368, commit `7b923e60a`). Still present on master at `add4be32f`, December 16, 2026.
- No standalone issue reports it, but the fix is open as [ggml-org/llama.cpp#32808](https://github.com/ggml-org/llama.cpp/pull/32808), "metal : support indexed bias in FLASH_ATTN_EXT (Inkling 2)". It adds the indexed bias to Metal's flash-attention kernels, so the op stays on the GPU. As of December 16, 2026 it is unreviewed, has merge conflicts with master, and was last updated December 10.
- Testers in that PR's thread report the same slowdown on M3 Ultra, M4 Pro and M5 machines. On an M3 Ultra at b13146, applying the PR took Inkling from 11.2 to 34.1 tok/s generation and from 155 to 978 tok/s prefill, faster than builds from before the regression. A rebase of the PR onto b13065 is shared at https://github.com/ahirner/wrinkling/blob/757f2f0/patches/llama-cpp-pr32808-metal-indexed-bias-fa.patch (a third-party repo; read it before applying).
- Watch #32808: once it merges and reaches a Homebrew release, the source build can go. The draft issue at the end of this file is probably unnecessary; if anything, the bisect result would fit better as a comment on #32808. Nothing has been posted.

## Symptom

On an M1 Ultra with `-fa on`, Inkling 2 Mini (`ggml-org/Inkling-2-Mini-GGUF:Q8_0`):

| Build | Graph splits | Generation | Prefill (13.3K tokens) |
|---|---|---|---|
| `bf062c601`, and the pinned `29b52d398` | 2 | ~22–24 tok/s | ~200 tok/s |
| `aa631e031` and later, including Homebrew 1.2.0 | 98 | ~9–12 tok/s | ~75–100 tok/s |

The model loads and answers correctly on the slow builds; only speed changes. The Homebrew packaging is not the cause: a source build of v1.2.0 behaves the same way.

## Cause

First bad commit: `aa631e031`, "ggml : clean up FA bias API" ([ggml-org/llama.cpp#33178](https://github.com/ggml-org/llama.cpp/pull/33178)), merged November 30, 2026. Found with `git bisect` between `29b52d398` (good) and `7b923e60a` (bad), then confirmed by benchmarking the commit and its parent.

Inkling adds an indexed bias to its attention scores. Before #33178, `build_attn_mha()` in `src/llama-graph.cpp` checked whether the layer's device supported flash attention with that bias. If it did not, the code kept ordinary flash attention on that device and folded the bias into the mask:

```cpp
if ((!cparams.offload_kqv && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) || !ggml_backend_dev_supports_op(dev, cur)) {
    // Keep ordinary flash attention on the layer device.
    ggml_flash_attn_ext_add_indexed_bias(cur, nullptr, nullptr);
    cur->src[3] = dense_bias_mask();
}
```

#33178 removed that fallback and calls `ggml_flash_attn_ext_set_bias()` on the flash-attention op unconditionally. Metal's `supports_op` in `ggml/src/ggml-metal/ggml-metal-device.m` rejects any flash-attention bias (`if (ggml_flash_attn_ext_has_bias(op)) return false;`), so the scheduler runs the flash-attention op of every attention layer on the CPU.

A fix would either restore the fallback for devices that reject the biased op, or add indexed-bias support to the Metal flash-attention kernel.

## Checking whether a release fixes it

The split count is a quick test that does not need a benchmark:

```sh
llama-server -hf ggml-org/Inkling-2-Mini-GGUF:Q8_0 --no-mmproj -lv 4 -c 8192 -fa on \
  --cache-type-k q8_0 --cache-type-v q8_0 --jinja --port 8081 2>&1 | grep 'sched_reserve: graph'
```

Stop it with Ctrl-C once the line prints. `splits = 2` is fixed; `splits = 98` is not. If it is fixed, follow "Removing the source build" in the README.

To bisect again, check out llama.cpp as a separate worktree, build only `llama-server` (`cmake --build build --config Release -j --target llama-server`), and use the split count as the `git bisect run` test: exit 0 for 10 or fewer splits, 1 for more, 125 when the build or the load fails. Each step takes a few minutes on the M1 Ultra.

## Draft upstream issue (not filed)

> **From Claude:** drafted and bisected by Claude on Ted's machine.
>
> **Title:** Metal: Inkling 2 Mini flash attention falls back to CPU since #33178 (2 → 98 graph splits, decode 2x slower)
>
> **Version:** 1.2.0 (build 13368, commit 7b923e60a), Homebrew and source builds; also present on master (add4be32f). macOS, Metal, Apple M1 Ultra 64 GB, `ggml-org/Inkling-2-Mini-GGUF:Q8_0`.
>
> Since #33178 (aa631e031, "ggml : clean up FA bias API"), Inkling 2 Mini with `-fa on` runs its flash attention on the CPU under Metal. The graph goes from 2 splits to 98, and decode speed drops by more than half: bf062c601 (parent) gives 2 splits, 24.3 t/s decode and 201.8 t/s prefill on 13.3K tokens; aa631e031 gives 98 splits, 11.6 t/s and 73.4 t/s. Bisected between 29b52d398 (good) and 7b923e60a (bad) using the split count as the test.
>
> Before #33178, `build_attn_mha()` fell back to ordinary flash attention with the bias folded into the mask when `ggml_backend_dev_supports_op()` rejected the biased op. #33178 removed that fallback and sets the bias unconditionally, and Metal's `supports_op` rejects any FA bias, so the scheduler assigns the FA op of every attention layer to the CPU. Restoring the fallback for devices that reject the biased op, or adding indexed-bias support to the Metal FA kernel, should fix it. Other backends without FA bias support may be affected the same way.
