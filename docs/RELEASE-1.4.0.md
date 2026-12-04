Download **OpenCodeLocal-Setup.exe** (Windows) or run the Linux/macOS one-line installer; existing installs keep their models and settings.

## New models: Qwen4-35B-A3B and Inkling 2 Mini

- **Qwen4-35B-A3B** is now the recommended model on PCs with 32 GB of RAM or more, including a 12 GB GPU. Its download is two files (35 GB). The second file is an n-gram table that llama.cpp reads from disk when it needs it, so the model uses about 24 GB of RAM, not 35.
- **Inkling 2 Mini** (Thinking Machines, Apache-2.0, 16.6 GB) is recommended on PCs with 24 GB of RAM. Qwen's published scores put it below Qwen4 on coding tasks. Its model card warns that it may delete or overwrite files without asking.
- Measured with llama.cpp b12977 at 64K context:

  | Model | 24 GB GPU | Simulated 12 GB card |
  |---|---|---|
  | Qwen4-35B-A3B Q4_K_M | 100 tok/s | 70 tok/s |
  | Inkling 2 Mini Q4_K_M | 90 tok/s | 65 tok/s |

  Tool calls work with both models.
- Both models need a recent llama.cpp: Qwen4 needs b12969 or newer and Inkling 2 Mini needs b12600 or newer. When you pick one of them, the installer updates an older llama.cpp on its own.
- Macs keep the existing models for now. rapid-mlx serves Inkling 2 Mini from version 1.1.0, which hasn't been tested here.

## Split GGUF downloads

Models split into several `-0000N-of-0000M.gguf` files now download completely, from the catalog and from `--hf` links. Before, the installer refused them.

## Updates

- OpenCode 2.4.4. Tested with Qwen4: answers, file edits, and the kill-by-name deny rules all work.
- @ai-sdk/openai-compatible 3.0.100.
- Node.js 26.14.0 LTS, used only for the npm fallback.
- llama.cpp is still whatever is newest at install time (b12977 today).

## Fixes

- **Updating OpenCode while a window is open.** Updating OpenCode while one of its windows was open failed and fell back to npm OpenCode 1.19.6. Now the running program is renamed aside: the open window keeps its version, and the next start uses the new one.
- **Narrower kill-by-name rules.** The kill-by-name deny rules now block only the programs OpenCode depends on (python, node, opencode, the terminal, llama-server). Stopping a process by its ID through a pipe is allowed again.
- **Remote model servers.** A remote engine lets `opencode-local` use a model served elsewhere on the network (any OpenAI-compatible server), so nothing has to run on this PC.
