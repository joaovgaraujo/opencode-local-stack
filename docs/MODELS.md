# Model catalog

`install.py` picks from a small, hand-curated catalog in `installer/catalog.py`.
Every filename and byte size in it was looked up against the Hugging Face API
(`/api/models/{repo}/tree/main`). Nothing here is guessed. If you add a model,
do the same (`curl https://huggingface.co/api/models/<repo>/tree/main`) rather
than typing a filename from memory; GGUF repos rename/reshuffle quant files
often enough that a guessed name is a real way to 404 mid-install.

## The models

| Model | Arch | Total / active params | Why it's here |
|---|---|---|---|
| **Qwen4-35B-A3B** | MoE | 35B / 3B (+20B n-gram embedding) | Default from 2026-12 where it fits. Split GGUF: part 2 is the n-gram table, which llama.cpp b12969+ reads from disk on demand, so RAM need is about part 1 + 4 GB. Measured with b12977 at 64K context, q8_0 K/V, `--fit`: 100 tok/s decode / 3,660 tok/s prefill on a 24 GB GPU; 70 / 3,050 on a simulated 12 GB card (26.3 GB private memory). Tool calls and OpenCode 2.4.4 edits work. On Macs: rapid-mlx 1.1.4 with `rapid-mlx/Qwen4-35B-A3B-4bit-MTP`, 48 GB Macs and up. |
| **Inkling 2 Mini** | MoE | 26.4B / 3.4B | Thinking Machines (2026-11), Apache-2.0; for 24 GB-RAM PCs. Same setup: 90 / 3,290 tok/s on the 24 GB GPU, 65 / 2,830 on a simulated 12 GB card (21.7 GB private memory). Needs b12600+. Its card warns it may delete or overwrite files without asking. On Macs it runs with rapid-mlx 1.1.4 (`mlx-community/Inkling-2-Mini-4bit`, 32 GB Macs and up). |
| **Mistral 5 Nano (NemoChonk 95B, Preview)** | MoE | 95.2B / 6.7B | Mistral and NVIDIA (2026-12-17), Mistral 5 Ecosystem Open-Weight License. Released in MXFP4, so the ggml-org MXFP4 GGUF (53.4 GB) is the original precision and the default; Unsloth's IQ2_XXS (26.8 GB), Q2_K_XL (38.3 GB) and Q3_K_XL (49.9 GB) are smaller. Needs llama.cpp b13518+ (support landed in b13445; b13518 adds recurrent rollback for its linear-attention layers). Measured with b13525 at 64K context, q8_0 K/V, `--fit`, on a 24 GB GPU with 64 GB RAM: 29 tok/s decode, 335 tok/s prefill on a 6K-token prompt, 54.5 GB RAM in use (`--load-mode none` reads the whole file into RAM), tool calls and the OpenCode 2.6.5 test pass. Offered as an option, not picked by default: it needs a 64 GB PC, and Qwen4 runs about three times faster on the same GPU. No Mac build yet: the MLX conversions need oMLX 0.8.6+, which this installer does not use, and rapid-mlx 1.2.1 cannot load it. |
| **Muse Glimmer 1.5** | Dense | 29.6B (incl. 1.8B vision encoder) | Meta (2026-12), Apache-2.0. 52 layers, three of every four sliding-window (2048 tokens), so the KV cache is small: 0.44 GB at 64K. Trained in INT4 with quantization-aware distillation, and Meta's INT4 Q4_K GGUF (15.7 GB) packs those trained codes without re-rounding, so it is the default; Unsloth's IQ2_M (12.2 GB) and Q3_K_XL (14.1 GB) and ggml-org's Q8_0 (29.6 GB) are the other choices. Needs llama.cpp b13489+ (PR #35153). Measured with b13525 at 64K context, q8_0 K/V, `--fit`, on a 24 GB GPU: 52 tok/s decode, 3,380 tok/s prefill on a 6K-token prompt with the correct answer, 15.7 GB of VRAM, all 53 layers on the GPU, tool calls and the OpenCode 2.6.5 test pass (14 s). Defaults to 64K context, unlike other dense models (32K). Text and tool calls only: the vision encoder and the DFlash drafter are not downloaded. Offered as an option, not picked by default. No Mac build yet: MLX conversions exist but have not been tried with rapid-mlx. |
| **Qwen3.6-35B-A3B** | MoE | 35B / 3B | The model this repo was originally built around, validated end-to-end, see [`RESULTS.md`](RESULTS.md). |
| **Gemma 4 26B-A4B** | MoE | 26B / 4B | Experts split between VRAM and RAM like Qwen3.6, smaller RAM footprint. |
| **Gemma 4 12B (Unified)** | Dense | 12B | Fits fully on an 8GB-class GPU at Q4_K_M. |
| **Gemma 4 E4B** | Dense | ~4B (elastic) | Smallest Gemma 4 text-capable size. |
| **Qwen3.5-4B** | Dense | 4B | Runs on almost anything, including CPU-only. |
| **Qwen3.5-9B** | Dense | 9B | Smallest Qwen that passed the agentic smoke test on a 16 GB Mac. |
| **Qwen3.8-27B** | Dense | 27B | Newest Qwen generation (2026-08); for 24 GB-class GPUs and 32 GB+ Macs. |
| **Nemotron 3.5 Lightning 30B-A3B** | Hybrid Mamba-2/MoE | ~33B / 3B | NVIDIA (2026-08). Few attention layers, so a small KV cache at long context. |
| **LFM2.5-24B-A2B** | MoE | 24B / 2.45B | Liquid AI (2026-10). Its card reports 48.09 on LiveClaw against 38.19 for Qwen3.6-35B-A3B. |
| **Ornith-1.0-35B** | MoE | 35B / 3B | deepreinforce-ai agentic-coding fine-tune of Qwen3.5-35B-A3B (2026-07), MIT. Its card reports SWE-bench Verified 75.6 and Terminal-Bench 2.1 64.2, against 73.4 and 52.5 for Qwen3.6-35B-A3B. |
| **Ornith-1.0-9B** | Dense | 9B | deepreinforce-ai agentic-coding fine-tune of Qwen3.5-9B (2026-07), MIT. |
| **Nemotron 3.5 Bolt E4B** | Dense | ~4B (elastic) | NVIDIA post-train of Gemma 4 E4B (2026-10). GGUF only. |

The last six were added on 2026-11-07 and are not yet measured on this stack.
Nemotron 3.5 Bolt E4B has no plain 4/6/8-bit MLX build, so it is hidden on
macOS; Qwen3.8-27B and Nemotron Lightning have 4-bit and 8-bit MLX builds only.

Each model offers 3–5 GGUF quantizations (Q3/Q4/Q5/Q6/Q8-class, all Unsloth
Dynamic quants) for the llama.cpp engine, **and** 3 MLX quantizations
(4bit/6bit/8bit, from `mlx-community`) for the rapid-mlx engine (macOS/Apple
Silicon only, see [`MACOS.md`](MACOS.md)). `python install.py --list-models`
prints the full list for both, with exact file/repo names and sizes.

## Two engines, two serving strategies

`hwdetect.pick_engine()` picks between them automatically: `rapidmlx` on
Apple Silicon Macs, `llamacpp` everywhere else. See [`MACOS.md`](MACOS.md)
for the rapid-mlx side (unified memory, no VRAM/RAM split; validated
end-to-end on a 16 GB Apple Silicon Mac, with measured footprints and context ceilings).
The rest of this doc covers the llama.cpp engine's two serving strategies:

- **MoE models** (Qwen3.6-35B-A3B, Gemma 4 26B-A4B, Nemotron 3.5 Lightning,
  LFM2.5-24B-A2B, Ornith-1.0-35B) run with `--fit on`: attention, the KV
  cache and as many expert layers as fit go in VRAM, the remaining experts in
  system RAM. The minimum VRAM (every expert in RAM) is about 3.2–6.6 GB by
  context and barely changes with quant size, which is what makes a 35B model
  usable on an 8 GB card; extra VRAM makes it faster.
- **Dense models** (everything else) run fully on GPU (`--fit` places every
  layer there when the file fits).
  VRAM has to hold the whole quant file plus the KV cache, so a bigger quant
  directly costs more VRAM.

## How the fit estimate works

`catalog.fit_verdict()` classifies each (model, quant, profile) as **fits**,
**tight**, or **won't fit**, using:

- MoE: `VRAM need ≈ 3.0–6.6 GB` (by context size, 16K–256K) · `RAM need ≈ quant size + 4 GB`
- Dense: `VRAM need ≈ quant size + 1.5–4.5 GB` (by context size, 16K–64K) · `RAM need ≈ 3 GB`

The fit check runs against the machine's **total** VRAM and RAM, keeping
**1 GB of VRAM** and **2 GB of RAM** in reserve for the desktop. It
deliberately ignores how much is free at the moment: free memory depends on
what else is open, so ranking on it made the recommended model change between
runs on the same machine. A selection that only meets the raw estimate is
marked **tight**, not **fits**. The default context also comes from total
VRAM: for MoE models 64K below 16 GB, 128K below 24 GB and 256K above, stepping
down when it doesn't fit; dense models default to 32K.

`--ctx N` (or the wizard) picks another context, for example 262,144
(Qwen3.6-35B-A3B's native maximum). For MoE models the KV cache is small:
Qwen3.6-35B-A3B Q4_K_M measured +6.3 GB of VRAM at 262,144 and +3.3 GB at
65,536 with every expert in RAM, q8_0 KV and `-ub 2048` (llama.cpp b12359).
Dense models are measured only up to 32,768; the 65,536 figure is extrapolated.

Free memory is not checked. A browser or the file cache gives RAM back when
the model loads, and `--fit` sizes the GPU part to whatever VRAM is free when
the server starts.

For the validated 8 GB-class setup, the recommendation is
**Qwen3.6-35B-A3B Q4_K_M** (`Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`) with all experts
in RAM (then `--cpu-moe`), q8 KV, and 65,536 context on any GPU with at least
5.5 GB total VRAM. It measured ~4.0 GB server VRAM and ~22.7 GB RAM. Below that,
auto mode selects the 32,768 profile instead. This keeps only the intended MoE experts in RAM; dense layers and KV
remain GPU-resident.

These remain conservative heuristics, not guarantees. `docs/RESULTS.md` shows
what the Qwen3.6 primary profile actually measured on real hardware (~4.0 GB
VRAM, ~22.7 GB RAM); expect similar ballpark numbers for the other MoE model,
and re-measure with `tests/vram_logger.ps1` / a `nvidia-smi -l` loop on your
own machine before trusting a number for capacity planning.

## Sources checked while building this catalog (2026-07)

GGUF (llama.cpp engine):
- [unsloth/Qwen3.6-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF)
- [unsloth/gemma-4-26B-A4B-it-GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)
- [unsloth/gemma-4-12b-it-GGUF](https://huggingface.co/unsloth/gemma-4-12b-it-GGUF)
- [unsloth/gemma-4-E4B-it-GGUF](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF)
- [unsloth/Qwen3.5-4B-GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF)
- [unsloth/Qwen3.5-9B-GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF)
- Added 2026-11: [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF), [unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF), [unsloth/LFM2.5-24B-A2B-GGUF](https://huggingface.co/unsloth/LFM2.5-24B-A2B-GGUF), [unsloth/Ornith-1.0-35B-GGUF](https://huggingface.co/unsloth/Ornith-1.0-35B-GGUF), [unsloth/Ornith-1.0-9B-GGUF](https://huggingface.co/unsloth/Ornith-1.0-9B-GGUF), [unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF)
- [ggml-org/llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases/latest) (asset names for backend/OS selection)
- [Can't disable thinking in gemma4 (26b-a4b) · llama.cpp Discussion #21338](https://github.com/ggml-org/llama.cpp/discussions/21338). Gemma 4's jinja template has known thinking/tool-call interplay quirks on some builds; if `reasoning_content`/tool calls look wrong, update llama.cpp first.

MLX (rapid-mlx engine, macOS, see [`MACOS.md`](MACOS.md)):
- [mlx-community/Qwen3.6-35B-A3B-4bit](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-4bit) (and `-6bit`/`-8bit`)
- [mlx-community/gemma-4-26b-a4b-it-4bit](https://huggingface.co/mlx-community/gemma-4-26b-a4b-it-4bit) (and `-6bit`/`-8bit`)
- [mlx-community/gemma-4-12B-it-4bit](https://huggingface.co/mlx-community/gemma-4-12B-it-4bit) (and `-6bit`/`-8bit`)
- [mlx-community/gemma-4-e4b-it-4bit](https://huggingface.co/mlx-community/gemma-4-e4b-it-4bit) (and `-6bit`/`-8bit`)
- [mlx-community/Qwen3.5-4B-4bit](https://huggingface.co/mlx-community/Qwen3.5-4B-4bit) (and `-6bit`/`-8bit`)
- [mlx-community/Qwen3.5-9B-4bit](https://huggingface.co/mlx-community/Qwen3.5-9B-4bit) (and `-6bit`/`-8bit`)
- Added 2026-11: [mlx-community/Qwen3.8-27B-4bit](https://huggingface.co/mlx-community/Qwen3.8-27B-4bit) (and `-8bit`), [mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit](https://huggingface.co/mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit) (and `-8bit`), [LiquidAI/LFM2.5-24B-A2B-MLX-4bit](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-MLX-4bit) (and `-6bit`/`-8bit`), [mlx-community/Ornith-1.0-35B-4bit](https://huggingface.co/mlx-community/Ornith-1.0-35B-4bit) and [mlx-community/Ornith-1.0-9B-4bit](https://huggingface.co/mlx-community/Ornith-1.0-9B-4bit) (each with `-6bit`/`-8bit`)
- [rapid-mlx PyPI project metadata](https://pypi.org/pypi/rapid-mlx/json). Used to resolve which of two identically-described GitHub repos is canonical (see `MACOS.md`)
- [raullenchai/Rapid-MLX](https://github.com/raullenchai/Rapid-MLX), canonical source per the PyPI metadata above
