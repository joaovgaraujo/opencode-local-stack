Download **OpenCodeLocal-Setup.exe** (Windows) or run the Linux/macOS one-line installer; existing installs keep their models and settings.

## OpenCode 2.6.5

The installer now installs OpenCode 2.6.5, released on 2026-12-19 (it was 2.4.4). The checks that passed on 2.4.4 pass again:

- **No internet:** webfetch fails with `Permission denied: webfetch`, including through Code Mode's `fetch`. curl fails at the dead proxy, and no update check runs.
- **Kill rules:** the rules that stop the agent from killing OpenCode's own processes by name still apply.
- **OpenCode test:** writing and running a Python file passes.

The `run`, `--auto` and `-m` flags the installer uses did not change. An OpenCode window that is open during the update keeps the old version until it is closed.

## Mistral 5 Nano measured, and a llama.cpp fix it needed

**The fix.** llama.cpp's "latest" release now only points to a build, and on 2026-12-19 it pointed to b13368 from three days earlier. Mistral 5 Nano needs b13518, so a fresh install of 1.5.0 got a llama.cpp too old to load it. The installer now takes the newest build that has binaries (b13525 today) when it is newer than the one the pointer names.

**The measurement.** Run with the installer's own server settings at 64K context on a 24 GB GPU with 64 GB RAM, llama.cpp b13525, MXFP4 file:

| | |
|---|---|
| Decode | 29 tok/s |
| Prompt processing | 335 tok/s (6,030-token prompt, correct answer) |
| Memory in use | 54.5 GB RAM, 23.9 GB VRAM |
| Tool call | correct |
| OpenCode 2.6.5 test, no internet | passes (55 s) |

The whole file is read into RAM, so it needs a 64 GB PC. Qwen4-35B-A3B decodes about three times faster on the same GPU, so Mistral 5 Nano stays an option the installer does not pick by default.
