# OpenCode Local 1.5.2

Download **OpenCodeLocal-Setup.exe** (Windows) or run the Linux/macOS one-line installer; existing installs keep their models and settings.

## Muse Glimmer 1.5

Meta's Muse Glimmer 1.5 (30B, dense, Apache-2.0, released 2026-12) is now in the model list as an option. The installer does not pick it by default. Meta's model card puts it ahead of Qwen4-35B-A3B on agentic coding (DeepSWE 74.1 vs 63.0, Terminal-Bench 4.1 34.9 vs 21.2).

The default file is Meta's own INT4 Q4_K GGUF (15.7 GB). The model was trained in INT4, and this file holds those trained weights without re-rounding them. Smaller (IQ2_M 12.2 GB, Q3_K_XL 14.1 GB) and larger (Q8_0 29.6 GB) files are also offered. It needs llama.cpp b13489 or newer, which the installer downloads.

Measured with the installer's own server settings at 64K context on a 24 GB GPU, llama.cpp b13525, INT4 Q4_K file:

| | |
|---|---|
| Decode | 52 tok/s |
| Prompt processing | 3,380 tok/s (6,022-token prompt, correct answer) |
| Memory in use | 15.7 GB VRAM, all 53 layers on the GPU; about 2 GB RAM |
| Tool call | correct |
| OpenCode 2.6.5 test, no internet | passes (14 s) |

Three of every four layers use a 2,048-token sliding window, so the KV cache is only 0.44 GB at 64K. The installer therefore defaults this model to 64K context; other dense models default to 32K.

It is a dense model, so the whole file has to fit on the GPU: Q4 needs a 24 GB card, and a 16 GB card gets Q3_K_XL at 32K. Only text and tool calls are set up; the vision encoder and the speculative-decoding drafter are not downloaded. There is no Mac build yet.
