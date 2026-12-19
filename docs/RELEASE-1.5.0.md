Download **OpenCodeLocal-Setup.exe** (Windows) or run the Linux/macOS one-line installer; existing installs keep their models and settings.

## OpenCode no longer goes online

OpenCode 2.4 reached the internet on its own. Its webfetch and websearch tools fetched any page (also through Code Mode's `fetch` and through subagents), it checked for updates every 10 minutes, and it downloaded its model list from models.dev. With 1.5.0, `opencode-local` blocks this by default:

- **OpenCode's own web access is off.** The webfetch and websearch tools are denied, and web search, the update check, session sharing, language-server downloads and the models.dev download are turned off.
- **Programs the agent runs get a dead proxy.** `HTTP_PROXY` and `HTTPS_PROXY` point at a port where nothing listens, so curl, Python, pip, npm, git and Node fail. `NO_PROXY` keeps this PC and a remote model server reachable.
- **Shell rules refuse the usual workarounds.** These are commands that change the proxy, Windows PowerShell's web cmdlets, .NET web and socket classes, BITS, certutil, raw sockets, ssh, scp and ftp.

Tested with OpenCode 2.4.4. A webfetch call now fails with `Permission denied: webfetch`, and the installer's OpenCode test (write and run a Python file) passes with the blocks in place.

**This is not a firewall.** When the model was told to reach a page by any means, it cleared the proxy with a PowerShell variable assignment and fetched the page with curl; OpenCode does not check assignments against its rules. A program the agent writes to a file and runs can also connect. For a hard guarantee, block the network at the OS or machine level.

To allow the internet again, run `opencode-local --allow-internet --save`, or set `"allow_internet": true` in `settings.json`; the installer also takes `--allow-internet`. The installer itself still downloads llama.cpp, OpenCode and the model, and the first OpenCode run still downloads ripgrep.

## New model: Mistral 5 Nano (NemoChonk 95B, Preview)

Mistral and NVIDIA's MoE from 2026-12-17: 95.2B parameters, 6.7B active, hybrid linear attention, released in MXFP4. Mistral's card puts it at 32.8 on Terminal-Bench 4.1 (Qwen4-35B-A3B: 21.2).

| Quant | Size | Source |
|---|---:|---|
| MXFP4 (default, the precision it was released in) | 53.4 GB | ggml-org |
| Q3_K_XL | 49.9 GB | Unsloth |
| Q2_K_XL | 38.3 GB | Unsloth |
| IQ2_XXS | 26.8 GB | Unsloth |

- **Memory:** MXFP4 needs about 64 GB of RAM and VRAM together.
- **llama.cpp:** it needs b13518 or newer, and the installer updates an older llama.cpp.
- **Option only:** it is listed but not picked by default, because it has not been measured on this stack yet.
- **No Mac version yet:** the MLX conversions need oMLX, and rapid-mlx cannot load this model.
