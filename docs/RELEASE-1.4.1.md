Download **OpenCodeLocal-Setup.exe** (Windows) or run the Linux/macOS one-line installer; existing installs keep their models and settings.

## Qwen4 and Inkling 2 Mini on Macs

Macs now run the new models with rapid-mlx 1.1.4 (was 1.0.5):

| Mac memory | Default model | Download |
|---|---|---:|
| 48 GB or more | Qwen4-35B-A3B, 4-bit with MTP | 31.8 GB |
| 32 GB | Inkling 2 Mini, 4-bit | 17.3 GB |
| Less than 32 GB | Earlier models, as before | |

Tested on a 48 GB Apple Silicon Mac that was busy with other work, so the speeds are a lower bound:

- **Qwen4:** 44 tok/s, using about 29 GB of memory.
- **Inkling 2 Mini:** 23 tok/s, using about 20 GB.
- **Full install with Inkling:** rapid-mlx setup, the four validation tests and the OpenCode test all pass.
- **Known issue:** Qwen4's first reply in a session is slow on rapid-mlx 1.1.4 (a 5.5K-token prompt took about a minute). Later turns reuse the cache.

## Fixes

- **OpenCode test failed on every install with 1.4.0.** OpenCode 2.4 removed the `--dir` flag from `opencode run`, and the installer's OpenCode test still passed it, so it reported FAIL even though OpenCode worked. The test now runs from the scratch folder instead. OpenCode itself and `opencode-local` were not affected.
- **Model picker prefers the newer models.** When several models fit, the picker now ranks Qwen4 and Inkling 2 Mini above older, larger ones. Before, a 48 GB Mac would have been offered Qwen3.6-35B ahead of Inkling.
