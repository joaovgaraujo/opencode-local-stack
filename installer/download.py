"""Resumable HTTP downloads and llama.cpp release asset selection.
Pure stdlib (urllib) so no extra dependency is needed on either OS."""
import json
import os
import platform
import re
import tarfile
import urllib.error
import urllib.request
import zipfile

LLAMACPP_LATEST_RELEASE_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"
LLAMACPP_TAG_RELEASE_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/{tag}"
LLAMACPP_RELEASES_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"

# (backend, os_name) -> list of regexes to try in order against release asset
# names; the first asset matched wins. Verified against a real "latest"
# release listing - see docs/MODELS.md for the snapshot.
ASSET_PATTERNS = {
    ("cuda", "Windows"): [r"^llama-.*-bin-win-cuda-12\.\d+-x64\.zip$",
                          r"^llama-.*-bin-win-cuda-\d+.*-x64\.zip$"],
    ("vulkan", "Windows"): [r"^llama-.*-bin-win-vulkan-x64\.zip$"],
    ("rocm", "Windows"): [r"^llama-.*-bin-win-rocm-[\d.]+-x64\.zip$",
                          r"^llama-.*-bin-win-hip-radeon-x64\.zip$"],
    ("cpu", "Windows"): [r"^llama-.*-bin-win-cpu-x64\.zip$"],
    ("vulkan", "Linux"): [r"^llama-.*-bin-ubuntu-vulkan-{arch}\.tar\.gz$"],
    ("rocm", "Linux"): [r"^llama-.*-bin-ubuntu-rocm-[\d.]+-x64\.tar\.gz$"],
    ("cpu", "Linux"): [r"^llama-.*-bin-ubuntu-{arch}\.tar\.gz$"],
    # Prebuilt Linux CUDA builds (since 2026-11): picked by pick_cuda_asset.
    # They need glibc 2.38+ (Ubuntu 24.04, Debian 13, Fedora 39 or newer);
    # older systems build from source (install.py --build-llamacpp).
    ("cuda", "Linux"): [r"^llama-.*-bin-ubuntu-cuda-[\d.]+-{arch}\.tar\.gz$"],
}
# CUDA runtime redistributable, only needed alongside the Windows CUDA build.
CUDART_PATTERNS = [r"^cudart-llama-bin-win-cuda-12\.\d+-x64\.zip$",
                    r"^cudart-llama-bin-win-cuda-\d+.*-x64\.zip$"]


def _fetch_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "opencode-local-installer"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def _cuda_version(name):
    m = re.search(r"-cuda-(\d+)\.(\d+)-", name)
    return (int(m.group(1)), int(m.group(2))) if m else None


def cpu_arch():
    """'x64' or 'arm64', as llama.cpp names its release assets."""
    m = platform.machine().lower()
    return "arm64" if m in ("arm64", "aarch64") else "x64"


def _plat(os_name):
    return {"Windows": ("win", ".zip"), "Linux": ("ubuntu", ".tar.gz")}[os_name]


def pick_cuda_asset(assets, prefix, cuda_driver, os_name="Windows"):
    """Newest CUDA build of `prefix` ("llama-" or "cudart-") for this OS and
    CPU that the driver can run; the oldest one when the driver version is
    unknown or too old for all of them."""
    plat, ext = _plat(os_name)
    tail = f"-{cpu_arch()}{ext}"
    cands = [(v, a) for a in assets
             if a["name"].startswith(prefix) and f"-{plat}-cuda-" in a["name"]
             and a["name"].endswith(tail) and (v := _cuda_version(a["name"]))]
    if not cands:
        return None
    cands.sort(key=lambda c: c[0])
    ok = [c for c in cands if cuda_driver and c[0] <= tuple(cuda_driver)]
    return (ok[-1] if ok else cands[0])[1]


def resolve_llamacpp_assets(backend, os_name, cuda_driver=None):
    """Return dict {'binary': asset_dict, 'cudart': asset_dict|None, 'tag'}
    for the given backend/os, or raise RuntimeError if nothing matches.
    cuda_driver = (major, minor) from nvidia-smi picks the CUDA build."""
    if os_name not in ("Windows", "Linux"):
        raise RuntimeError(f"No prebuilt llama.cpp release for OS {os_name!r}. "
                            f"Build from source: https://github.com/ggml-org/llama.cpp")
    patterns = [p.replace("{arch}", cpu_arch()) for p in ASSET_PATTERNS.get((backend, os_name), [])]
    if not patterns:
        raise RuntimeError(f"No known llama.cpp release asset for backend={backend} os={os_name}")

    release = _fetch_json(LLAMACPP_LATEST_RELEASE_API)
    assets = release.get("assets", [])
    # Since v0.9.0 (2026-11) "latest" is a versioned release that ships only
    # nightly-tag.txt, naming the bNNNN build release that holds the binaries
    # (those builds are now marked prerelease, so /latest skips them).
    if not any(a["name"].startswith("llama-") for a in assets):
        pointer = next((a for a in assets if a["name"] == "nightly-tag.txt"), None)
        if pointer:
            req = urllib.request.Request(pointer["browser_download_url"],
                                         headers={"User-Agent": "opencode-local-installer"})
            with urllib.request.urlopen(req, timeout=30) as r:
                tag = r.read().decode("utf-8", "replace").strip()
            if re.fullmatch(r"b\d+", tag):
                release = _fetch_json(LLAMACPP_TAG_RELEASE_API.format(tag=tag))
                assets = release.get("assets", [])
        # 2026-12-19: the pointer named b13368 (from 2026-12-16) while builds
        # ran to b13525, too old for models added since (NemoChonk needs
        # b13518). Take the newest bNNNN build that has binaries when it is
        # newer than the pointer.
        try:
            recent = _fetch_json(LLAMACPP_RELEASES_API)
        except (OSError, ValueError):
            recent = []
        def _num(rel):
            m = re.fullmatch(r"b(\d+)", (rel or {}).get("tag_name") or "")
            return int(m.group(1)) if m else -1
        builds = [r for r in recent if _num(r) >= 0 and not r.get("draft")
                  and any(a["name"].startswith("llama-") for a in r.get("assets", []))]
        if builds:
            newest = max(builds, key=_num)
            if _num(newest) > _num(release):
                release, assets = newest, newest.get("assets", [])

    def match_first(pats):
        for pat in pats:
            for a in assets:
                if re.match(pat, a["name"]):
                    return a
        return None

    binary = (pick_cuda_asset(assets, "llama-", cuda_driver, os_name)
              if backend == "cuda" else None) or match_first(patterns)
    if not binary:
        raise RuntimeError(f"Could not find a llama.cpp release asset matching {patterns} "
                            f"in release {release.get('tag_name')}. "
                            f"Check https://github.com/ggml-org/llama.cpp/releases/latest")
    cudart = None
    if backend == "cuda":
        want = _cuda_version(binary["name"])
        plat, ext = _plat(os_name)
        cudart = next((a for a in assets if a["name"].startswith("cudart-")
                       and f"-{plat}-cuda-" in a["name"]
                       and _cuda_version(a["name"]) == want
                       and a["name"].endswith(f"-{cpu_arch()}{ext}")), None)
        if cudart is None and os_name == "Windows":
            cudart = match_first(CUDART_PATTERNS)
    return {"binary": binary, "cudart": cudart, "tag": release.get("tag_name")}


def download_file(url, dest_path, progress_cb=None, resume=True):
    """Download url to dest_path with Range-based resume. progress_cb(done_bytes,
    total_bytes) is called periodically if given. Raises on failure; caller
    decides whether to retry."""
    tmp_path = dest_path + ".part"
    existing = 0
    if resume and os.path.exists(tmp_path):
        existing = os.path.getsize(tmp_path)

    req = urllib.request.Request(url, headers={"User-Agent": "opencode-local-installer"})
    if existing:
        req.add_header("Range", f"bytes={existing}-")

    with urllib.request.urlopen(req, timeout=60) as resp:
        status = getattr(resp, "status", 200)
        if existing and status != 206:
            # Server ignored our Range request - restart from scratch.
            existing = 0
            mode = "wb"
        else:
            mode = "ab" if existing else "wb"

        content_length = int(resp.headers.get("Content-Length", 0) or 0)
        content_range = resp.headers.get("Content-Range", "")
        range_total = content_range.rsplit("/", 1)[-1]
        if "/" in content_range and range_total.isdigit():
            total = int(range_total)
        else:
            total = existing + content_length if content_length else 0
        done = existing
        chunk_size = 1024 * 1024
        os.makedirs(os.path.dirname(os.path.abspath(dest_path)) or ".", exist_ok=True)
        with open(tmp_path, mode) as f:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if progress_cb:
                    progress_cb(done, total)

    if total and done != total:
        raise OSError(f"Incomplete download for {os.path.basename(dest_path)}: "
                      f"received {done} of {total} bytes")
    os.replace(tmp_path, dest_path)


def _check_safe_path(name, dest_dir, dest_real):
    """Reject an archive entry whose name would escape dest_dir (zip-slip:
    '../' traversal or an absolute path)."""
    target = os.path.realpath(os.path.join(dest_dir, name))
    if not (target == dest_real or target.startswith(dest_real + os.sep)):
        raise RuntimeError(f"Refusing to extract unsafe archive entry: {name!r}")


def extract_archive(archive_path, dest_dir):
    """Extract a .zip or .tar.gz release asset into dest_dir.

    Validate every entry before extracting anything. Regular entries reject
    path traversal, while tar symlinks are allowed only when they are relative
    links that stay inside the destination and do not contain ``..`` path
    components. This supports the relative shared-library links shipped by
    llama.cpp without allowing an archive to redirect extraction outside the
    destination. Hardlinks remain rejected because they are not needed by the
    release assets and are harder to validate safely across archive orderings.
    """
    os.makedirs(dest_dir, exist_ok=True)
    dest_real = os.path.realpath(dest_dir)
    if archive_path.endswith(".zip"):
        with zipfile.ZipFile(archive_path) as zf:
            for name in zf.namelist():
                _check_safe_path(name, dest_dir, dest_real)
            zf.extractall(dest_dir)
    elif archive_path.endswith(".tar.gz") or archive_path.endswith(".tgz"):
        with tarfile.open(archive_path) as tf:
            members = tf.getmembers()
            for m in members:
                _check_safe_path(m.name, dest_dir, dest_real)
                if m.islnk():
                    raise RuntimeError(f"Refusing to extract hardlink archive "
                                       f"entry: {m.name!r} -> {m.linkname!r}")
                if m.issym():
                    link_parts = m.linkname.replace("\\", "/").split("/")
                    if os.path.isabs(m.linkname) or ".." in link_parts:
                        raise RuntimeError(f"Refusing to extract unsafe symlink archive "
                                            f"entry: {m.name!r} -> {m.linkname!r}")
                    link_target = os.path.normpath(os.path.join(
                        os.path.dirname(m.name), m.linkname))
                    _check_safe_path(link_target, dest_dir, dest_real)
            tf.extractall(dest_dir, members=members)
    else:
        raise RuntimeError(f"Don't know how to extract: {archive_path}")


def download_with_retries(url, dest_path, progress_cb=None, attempts=5):
    last_err = None
    for attempt in range(1, attempts + 1):
        try:
            download_file(url, dest_path, progress_cb=progress_cb, resume=True)
            return
        except (urllib.error.URLError, OSError) as e:
            last_err = e
    raise RuntimeError(f"Download failed after {attempts} attempts: {url}\nLast error: {last_err}")
