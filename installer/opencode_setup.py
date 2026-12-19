"""OpenCode install + config + smoke test, cross-platform.

Node/npm are never installed silently - we print the right command and stop.
When the caller opts in via install_node=True we use a first-party, no-sudo
installer on every platform (see try_install_node): winget on Windows,
Homebrew on macOS, and on Linux the official nodejs.org tarball extracted
into a project-local ./node directory (same pattern as the llama.cpp
prebuilt download - nothing touches the system).
"""
import os
import platform
import shutil
import subprocess
import tarfile


def find_node():
    return shutil.which("node")


def find_npm():
    return shutil.which("npm")


def node_install_hint():
    system = platform.system()
    if system == "Windows":
        return "winget install -e --id OpenJS.NodeJS.LTS"
    if system == "Darwin":
        return ("one of:\n"
                "    brew install node                  # Homebrew\n"
                "    (or install via nvm: https://github.com/nvm-sh/nvm)")
    return ("one of:\n"
            "    python install.py --install-node   # official tarball into ./node, no sudo\n"
            "    sudo apt install nodejs npm        # Debian/Ubuntu\n"
            "    sudo dnf install nodejs npm        # Fedora\n"
            "    sudo pacman -S nodejs npm          # Arch\n"
            "    (or install via nvm: https://github.com/nvm-sh/nvm)")


def refresh_windows_path():
    """winget and the Node installer write PATH to the registry; a running
    process (this one, or a terminal opened earlier) keeps its old copy.
    Reload machine + user PATH so node, npm and opencode are found now."""
    if platform.system() != "Windows":
        return
    import winreg
    parts = []
    for hive, key in ((winreg.HKEY_LOCAL_MACHINE,
                       r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
                      (winreg.HKEY_CURRENT_USER, "Environment")):
        try:
            with winreg.OpenKey(hive, key) as k:
                parts.append(os.path.expandvars(winreg.QueryValueEx(k, "Path")[0]))
        except OSError:
            pass
    parts.append(os.environ.get("PATH", ""))
    seen, merged = set(), []
    for entry in os.pathsep.join(parts).split(os.pathsep):
        key = entry.strip().rstrip("\\").lower()
        if key and key not in seen:  # keep it short: cmd.exe chokes on a huge PATH
            seen.add(key)
            merged.append(entry.strip())
    os.environ["PATH"] = os.pathsep.join(merged)


def install_node_windows():
    subprocess.run(["winget", "install", "-e", "--id", "OpenJS.NodeJS.LTS",
                     "--accept-source-agreements", "--accept-package-agreements"])
    refresh_windows_path()
    return find_node()


def install_node_macos():
    brew = shutil.which("brew")
    if not brew:
        return None
    subprocess.run([brew, "install", "node"], check=False)
    return find_node()


NODE_VERSION = "26.14.0"  # current LTS (Lithium)

_LINUX_NODE_ARCHES = {"x86_64": "x64", "amd64": "x64", "aarch64": "arm64", "arm64": "arm64"}
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def local_node_bins():
    """bin folders of a Node the installer unpacked into <repo>/node."""
    import glob
    return sorted(glob.glob(os.path.join(ROOT, "node", "node-v*", "bin")), reverse=True)


def add_local_tools_to_path():
    """Linux/macOS: make the installer's own Node and ~/.local/bin (where npm
    puts OpenCode for a system Node) visible to this process and its children;
    OpenCode's launcher needs `node` on PATH."""
    if platform.system() == "Windows":
        return
    extra = local_node_bins() + [os.path.join(os.path.expanduser("~"), ".local", "bin")]
    parts = os.environ.get("PATH", "").split(os.pathsep)
    os.environ["PATH"] = os.pathsep.join([d for d in extra if d not in parts] + parts)


def install_node_linux(log):
    """Download the official nodejs.org tarball (Linux or macOS) into
    <repo>/node and put its bin/ on this process's PATH. Project-local and
    sudo-free, like the llama.cpp prebuilt download; the system is never
    modified."""
    from . import download

    arch = _LINUX_NODE_ARCHES.get(platform.machine().lower())
    if not arch:
        log(f"No official Node build for architecture {platform.machine()!r}.")
        return None
    root = ROOT
    node_dir = os.path.join(root, "node")
    os_tag = "darwin" if platform.system() == "Darwin" else "linux"
    dist = f"node-v{NODE_VERSION}-{os_tag}-{arch}"
    bin_dir = os.path.join(node_dir, dist, "bin")
    if not os.path.exists(os.path.join(bin_dir, "node")):
        url = f"https://nodejs.org/dist/v{NODE_VERSION}/{dist}.tar.gz"
        archive = os.path.join(node_dir, f"{dist}.tar.gz")
        os.makedirs(node_dir, exist_ok=True)
        log(f"Downloading Node v{NODE_VERSION} ({arch}) from nodejs.org ...")
        download.download_with_retries(url, archive)
        with tarfile.open(archive) as tf:
            try:
                # the tarball ships bin -> ../lib symlinks, which
                # download.extract_archive's stricter policy rejects
                tf.extractall(node_dir, filter="data")
            except TypeError:  # Python < 3.12: no extraction filters
                tf.extractall(node_dir)
        os.remove(archive)
    os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
    node = find_node()
    if node:
        log(f"Node v{NODE_VERSION} ready in {bin_dir}")
        log(f"  (for your shell: export PATH=\"{bin_dir}:$PATH\")")
    return node


def try_install_node(log):
    """Install Node when the caller opts in, using a first-party, no-sudo
    installer per platform: winget on Windows, Homebrew on macOS (if present),
    the official nodejs.org tarball into ./node on Linux. Returns the node
    path on success, else None (caller falls back to node_install_hint())."""
    system = platform.system()
    if system == "Windows":
        log("Installing Node LTS via winget ...")
        return install_node_windows()
    if system == "Darwin":
        if shutil.which("brew"):
            log("Installing Node via Homebrew (brew install node) ...")
            node = install_node_macos()
            if node:
                return node
        return install_node_linux(log)   # nodejs.org macOS tarball, no Homebrew needed
    if system == "Linux":
        return install_node_linux(log)
    return None


# OpenCode 2.x ships only as release binaries on GitHub (npm's opencode-ai
# stops at 1.19.x), so the installer downloads the binary into <repo>/opencode
# and needs no Node.js for it. npm 1.19.6 remains the fallback. Tested with
# 2.4.4 (2026-12-04, with Qwen4 on llama.cpp b12977): our provider config, the
# kill-by-name deny rules, file edits and existing 1.19 sessions all work; sessions created by 2.x are not visible to 1.19.
# 2.6.5 (2026-12-19): run/--auto/-m unchanged; the no-internet settings and
# the kill-by-name rules still apply, and no update check runs.
OPENCODE_VERSION = "2.6.5"
OPENCODE_REPO = "anomalyco/opencode"
OPENCODE_NPM_VERSION = "1.19.6"
OPENAI_COMPAT_VERSION = "3.0.100"
OPENCODE_DIR_NAME = "opencode"


def _opencode_asset():
    arch = "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x64"
    system = platform.system()
    if system == "Windows":
        return f"opencode-windows-{arch}.zip"
    if system == "Darwin":
        return f"opencode-darwin-{arch}.zip"
    return f"opencode-linux-{arch}.tar.gz"


def local_opencode():
    """The OpenCode binary the installer downloaded, or None."""
    name = "opencode.exe" if platform.system() == "Windows" else "opencode"
    path = os.path.join(ROOT, OPENCODE_DIR_NAME, name)
    return path if os.path.isfile(path) else None


def _binary_version(exe):
    try:
        out = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=60,
                             encoding="utf-8", errors="replace").stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m = __import__("re").search(r"(\d+\.\d+\.\d+)", out or "")
    return m.group(1) if m else None


def _move_aside_running(target, log):
    """Make room for a new OpenCode in target while the old one may be running.
    Deleting the folder fails on Windows while opencode.exe runs, and the update
    then fell back to npm 1.19. A running exe can still be renamed, so each file
    is renamed to *.old-<time> (removed on a later update once nothing uses it)."""
    import glob
    import time
    for stale in glob.glob(os.path.join(target, "*.old-*")):
        try:
            os.remove(stale)
        except OSError:
            pass
    if not os.path.isdir(target):
        return
    stamp = str(int(time.time()))
    for name in os.listdir(target):
        p = os.path.join(target, name)
        if ".old-" in name:
            continue
        if os.path.isdir(p):
            shutil.rmtree(p, ignore_errors=True)
            continue
        try:
            os.remove(p)
        except OSError:
            try:
                os.replace(p, f"{p}.old-{stamp}")
                log(f"  {name} is in use (an OpenCode window is open); the open window keeps "
                    "the old version until it is closed")
            except OSError:
                pass


def install_opencode_binary(log):
    """Download OpenCode OPENCODE_VERSION from its GitHub release into
    <repo>/opencode, verified against the release's SHA256SUMS. Returns the
    binary path, or None (the caller then falls back to npm)."""
    import hashlib
    import tempfile
    from . import download
    existing = local_opencode()
    if existing and _binary_version(existing) == OPENCODE_VERSION:
        log(f"  OpenCode {OPENCODE_VERSION} already installed: {existing}")
        return existing
    asset = _opencode_asset()
    base = f"https://github.com/{OPENCODE_REPO}/releases/download/v{OPENCODE_VERSION}/"
    tmp = tempfile.mkdtemp(prefix="opencode-dl-")
    archive = os.path.join(tmp, asset)
    sums = os.path.join(tmp, "SHA256SUMS")
    log(f"Downloading OpenCode {OPENCODE_VERSION} ({asset}) ...")
    try:
        download.download_with_retries(base + asset, archive)
        download.download_with_retries(base + "SHA256SUMS", sums)
        want = next((ln.split()[0] for ln in open(sums, encoding="utf-8")
                     if ln.strip().endswith(asset)), None)
        h = hashlib.sha256()
        with open(archive, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        if not want or h.hexdigest() != want.lower():
            log("  checksum mismatch for the OpenCode download; not installing it")
            return None
        target = os.path.join(ROOT, OPENCODE_DIR_NAME)
        _move_aside_running(target, log)
        download.extract_archive(archive, target)
    except (OSError, RuntimeError, ValueError) as e:
        log(f"  could not download OpenCode {OPENCODE_VERSION}: {e}")
        return None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    exe = local_opencode()
    if exe and platform.system() != "Windows":
        os.chmod(exe, 0o755)
    if not exe or _binary_version(exe) != OPENCODE_VERSION:
        log("  the downloaded OpenCode doesn't run here")
        return None
    log(f"  OpenCode {OPENCODE_VERSION} -> {exe}")
    return exe


def install_opencode_command(exe, log):
    """Put a plain `opencode` command on PATH that runs the downloaded binary,
    and remove the npm opencode-ai 1.x an earlier install added: a 1.x opencode
    can't see sessions created by 2.x, so two versions would be confusing."""
    if platform.system() == "Windows":
        if find_npm():
            r = subprocess.run(["npm", "ls", "-g", "--depth=0", "opencode-ai"],
                               capture_output=True, text=True, shell=True)
            if "opencode-ai@" in (r.stdout or ""):
                running = subprocess.run(
                    ["powershell", "-NoProfile", "-Command",
                     "Get-CimInstance Win32_Process -Filter \"Name='opencode.exe'\" | "
                     "Where-Object { $_.ExecutablePath -match 'node_modules' } | "
                     "Select-Object -ExpandProperty ProcessId"],
                    capture_output=True, text=True).stdout.strip()
                if running:
                    log("  the old npm OpenCode (1.x) is still open; close it and re-run setup "
                        "to remove it (the new one is used either way)")
                else:
                    subprocess.run(["npm", "uninstall", "-g", "opencode-ai"],
                                   capture_output=True, text=True, shell=True)
                    log("  removed the old npm opencode-ai (1.x)")
        folder = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "WindowsApps")
        if os.path.isdir(folder):
            with open(os.path.join(folder, "opencode.cmd"), "w", encoding="utf-8",
                      newline="") as f:
                f.write(f'@echo off\r\n"{exe}" %*\r\n')
            log(f"  `opencode` command -> {exe}")
        return
    local_bin = os.path.join(os.path.expanduser("~"), ".local", "bin")
    os.makedirs(local_bin, exist_ok=True)
    link = os.path.join(local_bin, "opencode")
    try:
        if os.path.islink(link) or os.path.isfile(link):
            os.remove(link)
        os.symlink(exe, link)
        log(f"  `opencode` command -> {exe}")
    except OSError as e:
        log(f"  could not link {link}: {e}")


def _npm_prefix_writable():
    """False when `npm install -g` would need sudo (a system Node from apt or
    a distro package installs globals under /usr)."""
    if platform.system() == "Windows":
        return True
    bin_dir = npm_global_bin()
    if not bin_dir:
        return True
    prefix = os.path.dirname(bin_dir)
    return os.access(prefix, os.W_OK) and os.access(os.path.join(prefix, "lib"), os.W_OK)


def npm_install_opencode(log):
    cmd = ["npm", "install", "-g", f"opencode-ai@{OPENCODE_NPM_VERSION}",
           f"@ai-sdk/openai-compatible@{OPENAI_COMPAT_VERSION}"]
    if not _npm_prefix_writable():
        # No sudo: install into ~/.local (opencode lands in ~/.local/bin)
        user_prefix = os.path.join(os.path.expanduser("~"), ".local")
        log(f"  npm's global folder needs root; installing OpenCode into {user_prefix}")
        cmd += ["--prefix", user_prefix]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       shell=(platform.system() == "Windows"))
    tail = (r.stdout or "").strip().splitlines()[-3:]
    if tail:
        log("\n".join(tail))
    if r.returncode != 0:
        log("npm install failed:\n" + "\n".join((r.stderr or "").strip().splitlines()[-5:]))
    return r.returncode == 0


def npm_global_bin():
    """Folder where `npm install -g` puts the opencode launcher."""
    npm = find_npm()
    if not npm:
        return None
    try:
        r = subprocess.run([npm, "prefix", "-g"], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=60,
                           shell=(platform.system() == "Windows"))
    except (OSError, subprocess.TimeoutExpired):
        return None
    prefix = (r.stdout or "").strip()
    if not prefix:
        return None
    return prefix if platform.system() == "Windows" else os.path.join(prefix, "bin")


def ensure_opencode_on_path(log):
    """Make `opencode` callable from this process and tell the user how to
    reach it from their own terminal. Returns True when it was found."""
    if shutil.which("opencode"):
        on_path = True
    else:
        on_path = False
        bin_dir = npm_global_bin()
        if bin_dir and os.path.isdir(bin_dir):
            os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
        if not shutil.which("opencode"):
            log("  OpenCode was not found after npm install; run "
                "`npm install -g opencode-ai` by hand and check its output.")
            return False
    exe = shutil.which("opencode")
    if not on_path:
        folder = os.path.dirname(exe)
        log(f"  NOTE: OpenCode is in {folder}, which your terminal's PATH may not include.")
        if platform.system() == "Windows":
            log("  Open a NEW PowerShell window before running `opencode`. If it is still "
                "not recognized, run it once as:")
            log(f'    & "{exe}"')
            log("  or add the folder to your user PATH:")
            log(f"    [Environment]::SetEnvironmentVariable('Path', "
                f"[Environment]::GetEnvironmentVariable('Path','User') + ';{folder}', 'User')")
        else:
            log(f'  Add it to your shell: export PATH="{folder}:$PATH"')
    return True


def opencode_config_dir():
    home = os.path.expanduser("~")
    return os.path.join(home, ".config", "opencode")


# Shell commands that kill, BY NAME, the programs OpenCode itself runs on. A local model restarting its
# own dev server ran `taskkill /F /IM python.exe` and `Get-Process python | Stop-Process -Force`, which
# also killed OpenCode and every other Python program on the PC. OpenCode checks each part of a
# pipeline on its own, `*` matches anything, case is ignored, and the last matching rule wins, so the
# catch-all "*": "allow" comes first. 2026-11-27: the rules used to deny every Stop-Process and every
# kill by name, which also refused stopping one process by its ID through a pipe
# (`Get-Process -Id 123 | Stop-Process`) and stopping other programs on remote machines over ssh.
# Now only the protected names are denied; listing them with Get-Process is denied too, since the
# pipe into Stop-Process cannot be seen from its own part. OpenCode 2.x reads these `bash` rules
# as `shell` rules (checked with `opencode debug config`, 2.4.2).
PROTECTED_NAMES = ("python", "py", "pythonw", "node", "bun", "opencode", "pwsh", "powershell",
                   "cmd", "conhost", "windowsterminal", "wt", "explorer", "llama-server")
KILL_RULES = {}
for _n in PROTECTED_NAMES:
    KILL_RULES[f"*taskkill*/IM*{_n}*"] = "deny"
    KILL_RULES[f"*Stop-Process*-Name*{_n}*"] = "deny"
    KILL_RULES[f"*Stop-Process*-ProcessName*{_n}*"] = "deny"
    KILL_RULES[f"Get-Process {_n}*"] = "deny"
    KILL_RULES[f"Get-Process -Name {_n}*"] = "deny"
    KILL_RULES[f"*pkill *{_n}*"] = "deny"
    KILL_RULES[f"*killall *{_n}*"] = "deny"
# Rules written by older versions of this installer; dropped when the config is rewritten.
OLD_KILL_RULES = ("*taskkill*/IM*", "*Stop-Process*-Name*", "Stop-Process", "Stop-Process -Force",
                  "Stop-Process -Force *", "*| Stop-Process*", "*|Stop-Process*", "*pkill *", "*killall *")


# ---- No internet (the default; settings.json "allow_internet": true turns it off).
# Checked 2026-12-19 with OpenCode 2.4.4 (and again with 2.6.5): by default it reaches the internet by
# itself. The agent's webfetch and websearch tools fetch any page (also through
# Code Mode's fetch and through subagents), an update check runs every 10
# minutes, the model list comes from models.dev, sessions can be shared, and
# language servers are downloaded on demand. Rules passed in OPENCODE_CONFIG,
# OPENCODE_CONFIG_CONTENT or OPENCODE_CONFIG_DIR were ignored by `opencode run`,
# so these settings go in the global config file, where they were obeyed.
OFFLINE_CONFIG = {"update": "disable", "share": "disabled", "websearch": False, "lsp": False}
OFFLINE_TOOLS = {"webfetch": "deny", "websearch": "deny"}
# Programs the agent starts in its shell get a proxy that does not exist
# (nothing listens on port 9), so curl, Python, pip, npm, git, Go and Node
# (NODE_USE_ENV_PROXY) fail to reach the internet; NO_PROXY keeps this PC and
# the model server reachable. The shell rules below refuse changing that
# proxy and the network commands that ignore it (Windows PowerShell 5.1's web
# cmdlets, .NET web and socket classes, BITS, certutil, raw sockets, ssh).
DEAD_PROXY = "http://127.0.0.1:9"
NET_RULES = {p: "deny" for p in (
    "*proxy*", "*Invoke-WebRequest*", "iwr *", "*Invoke-RestMethod*", "irm *", "*WebClient*",
    "*HttpClient*", "*WebRequest*", "*Net.Sockets*", "*TcpClient*", "*Start-BitsTransfer*",
    "*bitsadmin*", "*certutil*", "*Test-NetConnection*", "*socket*", "*create_connection*",
    "*net.connect*", "ssh *", "scp *", "sftp *", "ftp *", "telnet *", "nc *", "ncat *",
    "socat *")}


def offline_env(extra_hosts=()):
    """Environment for an OpenCode run without internet. extra_hosts: the
    remote model server, so it stays reachable through NO_PROXY."""
    hosts = ["localhost", "127.0.0.1", "::1"] + [h for h in extra_hosts if h]
    env = {"OPENCODE_DISABLE_MODELS_FETCH": "1", "OPENCODE_DISABLE_AUTOUPDATE": "1",
           "OPENCODE_DISABLE_FREE_MODELS": "1", "NODE_USE_ENV_PROXY": "1"}
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        env[name] = env[name.lower()] = DEAD_PROXY
    env["NO_PROXY"] = env["no_proxy"] = ",".join(hosts)
    return env


def with_kill_rules(permission, offline=True):
    """permission block with KILL_RULES (and NET_RULES when offline) added;
    rules the user already set for the same patterns are kept. With offline
    False, the NET_RULES and tool denials this installer added are removed."""
    permission = dict(permission) if isinstance(permission, dict) else {}
    bash = permission.get("bash")
    if isinstance(bash, str):
        bash = {"*": bash}
    elif not isinstance(bash, dict):
        bash = {}
    out = {"*": bash.get("*", "allow")}
    out.update({k: v for k, v in bash.items() if k != "*" and k not in OLD_KILL_RULES})
    for pattern, effect in KILL_RULES.items():
        out.setdefault(pattern, effect)
    for pattern, effect in NET_RULES.items():
        if offline:
            out.setdefault(pattern, effect)
        elif out.get(pattern) == effect:
            del out[pattern]
    permission["bash"] = out
    for tool, effect in OFFLINE_TOOLS.items():
        if offline:
            permission[tool] = effect
        elif permission.get(tool) == effect:
            del permission[tool]
    return permission


def install_config(opencode_json_path, offline=True):
    """Merge this stack's provider + default model into the user's global
    OpenCode config, keeping anything else they configured (other providers,
    agents, MCP servers...). An unreadable existing file is kept as .bak.
    offline: add (or, when False, remove) the no-internet settings above."""
    import json
    cfg_dir = opencode_config_dir()
    os.makedirs(cfg_dir, exist_ok=True)
    dest = os.path.join(cfg_dir, "opencode.json")
    with open(opencode_json_path, encoding="utf-8") as f:
        ours = json.load(f)
    merged = {}
    if os.path.exists(dest):
        try:
            with open(dest, encoding="utf-8") as f:
                merged = json.load(f)
            if not isinstance(merged, dict):
                raise ValueError("not an object")
        except ValueError:
            shutil.copyfile(dest, dest + ".bak")
            merged = {}
    merged["$schema"] = ours["$schema"]
    merged["model"] = ours["model"]
    providers = merged.get("provider") if isinstance(merged.get("provider"), dict) else {}
    providers.update(ours["provider"])
    merged["provider"] = providers
    merged["permission"] = with_kill_rules(merged.get("permission"), offline)
    for key, value in OFFLINE_CONFIG.items():
        if offline:
            merged[key] = value
        elif merged.get(key) == value:
            del merged[key]
    with open(dest, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2)
        f.write("\n")
    return dest


def find_opencode():
    """Path of the OpenCode to run: the installer's own binary first, then an
    npm install, or None.

    On Windows npm installs three launchers: opencode.ps1, opencode.cmd and a
    shell script. PowerShell prefers the .ps1, which the default execution
    policy blocks ("running scripts is disabled"), so OpenCode looks missing
    in every folder. The .cmd launcher is never blocked; use it."""
    local = local_opencode()
    if local:
        return local
    if platform.system() == "Windows":
        refresh_windows_path()
        exe = shutil.which("opencode.cmd")
        if not exe:
            bin_dir = npm_global_bin()
            cand = os.path.join(bin_dir, "opencode.cmd") if bin_dir else None
            exe = cand if cand and os.path.exists(cand) else None
        return exe
    add_local_tools_to_path()
    exe = shutil.which("opencode")
    if not exe:
        bin_dir = npm_global_bin()
        cand = os.path.join(bin_dir, "opencode") if bin_dir else None
        exe = cand if cand and os.path.exists(cand) else None
    return exe


def powershell_scripts_blocked():
    """True when PowerShell's effective execution policy blocks unsigned local
    scripts (Restricted / AllSigned / Undefined), which is what makes a plain
    `opencode` fail in PowerShell on Windows."""
    if platform.system() != "Windows":
        return False
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", "Get-ExecutionPolicy"],
                           capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return False
    return r.stdout.strip() in ("Restricted", "AllSigned", "Undefined")


def allow_powershell_scripts(log):
    """Set the CurrentUser execution policy to RemoteSigned: local scripts
    (npm's opencode.ps1) run, downloaded unsigned scripts still don't. No
    admin rights needed; affects only this Windows user."""
    subprocess.run(["powershell", "-NoProfile", "-Command",
                    "Set-ExecutionPolicy -Scope CurrentUser RemoteSigned -Force"],
                   capture_output=True, text=True)
    ok = not powershell_scripts_blocked()
    log("  PowerShell scripts allowed for this user (RemoteSigned)." if ok else
        "  Could not change the PowerShell policy; `opencode-local` works anyway.")
    return ok


def _ensure_local_bin_on_path(log):
    """~/.local/bin holds opencode-local (and OpenCode for a system Node).
    Ubuntu's ~/.profile adds it at login; macOS's zsh doesn't. Add one guarded
    line to the login profile when it is missing, so a new terminal finds it."""
    local_bin = os.path.join(os.path.expanduser("~"), ".local", "bin")
    if local_bin in os.environ.get("PATH", "").split(os.pathsep):
        return
    profile = os.path.join(os.path.expanduser("~"),
                           ".zprofile" if platform.system() == "Darwin" else ".profile")
    line = 'export PATH="$HOME/.local/bin:$PATH"  # added by opencode-local-stack'
    try:
        existing = open(profile, encoding="utf-8").read() if os.path.exists(profile) else ""
        if ".local/bin" in existing:
            return
        with open(profile, "a", encoding="utf-8") as f:
            f.write(("\n" if existing and not existing.endswith("\n") else "") + line + "\n")
        log(f"  added ~/.local/bin to PATH in {profile} (open a new terminal to use it)")
    except OSError as e:
        log(f"  add ~/.local/bin to your PATH to use opencode-local ({e})")


def install_launcher(root, python_exe, log):
    """Install the `opencode-local` command so it works from any folder.

    Windows: opencode-local.cmd in npm's global folder (on PATH: it is where
    opencode.cmd lives), else the per-user WindowsApps folder, which Windows
    puts on PATH by default. A .cmd is never blocked by PowerShell's execution
    policy. Linux: ~/.local/bin/opencode-local. A copy also goes in the repo."""
    start_py = os.path.join(root, "start.py")
    windows = platform.system() == "Windows"
    if windows:
        # No setlocal on purpose: when this runs in a cmd window whose PATH
        # predates the Node install (e.g. one opened by Windows Terminal), the
        # npm folder is added to that window, so a plain `opencode` (such as
        # the "opencode -s <session>" hint OpenCode prints) works there too.
        # Python only prepares (server, config) and cleans up afterwards;
        # this batch file runs OpenCode itself. A model that runs
        # `taskkill /IM python.exe` to restart its own dev server used to
        # kill the Python wrapper and orphan OpenCode, garbling the window.
        body = ('@echo off\r\n'
                'where opencode >nul 2>nul || set "PATH=%APPDATA%\\npm;%PATH%"\r\n'
                'set "OCL_NEXT=%TEMP%\\opencode-local-%RANDOM%%RANDOM%.cmd"\r\n'
                f'"{python_exe}" "{start_py}" --prepare "%OCL_NEXT%" %*\r\n'
                'if errorlevel 3 exit /b 0\r\n'
                'if errorlevel 1 exit /b 1\r\n'
                'call "%OCL_NEXT%"\r\n'
                'set "OCL_RC=%ERRORLEVEL%"\r\n'
                f'"{python_exe}" "{start_py}" --after "%OCL_NEXT%"\r\n'
                'exit /b %OCL_RC%\r\n')
        targets = [npm_global_bin(),
                   os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "WindowsApps")]
        name = "opencode-local.cmd"
    else:
        body = ('#!/usr/bin/env sh\n'
                'NEXT=$(mktemp "${TMPDIR:-/tmp}/opencode-local.XXXXXX")\n'
                f'"{python_exe}" "{start_py}" --prepare "$NEXT" "$@"\n'
                'rc=$?\n'
                'if [ "$rc" -ne 0 ]; then rm -f "$NEXT"; [ "$rc" -eq 3 ] && exit 0; exit "$rc"; fi\n'
                'sh "$NEXT"\n'
                'rc=$?\n'
                f'"{python_exe}" "{start_py}" --after "$NEXT"\n'
                'exit "$rc"\n')
        targets = [os.path.join(os.path.expanduser("~"), ".local", "bin")]
        name = "opencode-local"
        _ensure_local_bin_on_path(log)
    with open(os.path.join(root, name), "w", encoding="utf-8", newline="") as f:
        f.write(body)
    if not windows:
        os.chmod(os.path.join(root, name), 0o755)
    # Every target, not just the first: a terminal can start with a PATH from
    # before Node.js was installed (seen with Windows Terminal), which then
    # lacks npm's folder but still has WindowsApps, on PATH since Windows setup.
    installed = []
    for folder in targets:
        if not folder or (windows and not os.path.isdir(folder)):
            continue
        try:
            os.makedirs(folder, exist_ok=True)
            dest = os.path.join(folder, name)
            with open(dest, "w", encoding="utf-8", newline="") as f:
                f.write(body)
            if not windows:
                os.chmod(dest, 0o755)
            log(f"  start command installed: {dest}")
            installed.append(dest)
        except OSError:
            continue
    if not installed:
        log(f"  could not put opencode-local on PATH; run it as {os.path.join(root, name)}")
        return None
    return installed[0]


def _run_opencode(args, cwd, timeout_s, env=None):
    exe = find_opencode()
    if not exe:
        return None
    windows = platform.system() == "Windows"
    p = subprocess.Popen([exe] + args, cwd=cwd, stdin=subprocess.DEVNULL,
                         env=dict(os.environ, **env) if env else None,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         encoding="utf-8", errors="replace", shell=windows,
                         **({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if windows
                            else {"start_new_session": True}))
    try:
        out, err = p.communicate(timeout=timeout_s)
        return subprocess.CompletedProcess(p.args, p.returncode, out, err)
    except subprocess.TimeoutExpired:
        # Kill the whole tree: killing only the opencode.cmd wrapper leaves
        # opencode.exe running with our pipes open, and communicate() then
        # waits forever.
        if windows:
            subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
        else:
            import signal
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except OSError:
                pass
        try:
            p.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            pass
        return None


def warm_up(scratch_dir, model_alias, timeout_s=180):
    os.makedirs(scratch_dir, exist_ok=True)
    return _run_opencode(["run", "--auto", "-m", model_alias,
                          "reply with: ready"], scratch_dir, timeout_s)


def agentic_smoke_test(scratch_dir, model_alias, timeout_s=360, env=None):
    """Ask OpenCode to write + run calc.py, then verify it actually printed 5.
    env: offline_env() to run it the way opencode-local does."""
    os.makedirs(scratch_dir, exist_ok=True)
    for f in ("calc.py",):
        p = os.path.join(scratch_dir, f)
        if os.path.exists(p):
            os.remove(p)
    _run_opencode(
        ["run", "--auto", "-m", model_alias,
         "Create a Python file calc.py that prints the sum of 2 and 3, then run it "
         "with 'python calc.py' and report the exact stdout."],
        scratch_dir, timeout_s, env,
    )
    calc_path = os.path.join(scratch_dir, "calc.py")
    if not os.path.exists(calc_path):
        return False
    python_exe = shutil.which("python") or shutil.which("python3")
    if not python_exe:
        return False
    r = subprocess.run([python_exe, calc_path], capture_output=True, text=True,
                        encoding="utf-8", errors="replace", timeout=30)
    return r.stdout.strip().startswith("5")
