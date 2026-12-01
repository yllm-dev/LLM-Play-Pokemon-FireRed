from __future__ import annotations

import io
import platform
import sys
import urllib.request
import zipfile
from pathlib import Path

from emulator.libretro_backend import default_core_filename


def resolve_buildbot_url() -> str:
    sys_name = platform.system().lower()
    machine = platform.machine().lower()
    if sys_name == "darwin":
        arch = "arm64" if machine in {"arm64", "aarch64"} else "x86_64"
        return f"https://buildbot.libretro.com/nightly/apple/osx/{arch}/latest/mgba_libretro.dylib.zip"
    if sys_name == "linux":
        arch = "aarch64" if machine in {"arm64", "aarch64"} else "x86_64"
        return f"https://buildbot.libretro.com/nightly/linux/{arch}/latest/mgba_libretro.so.zip"
    if sys_name == "windows":
        arch = "x86_64" if "64" in machine else "x86"
        return f"https://buildbot.libretro.com/nightly/windows/{arch}/latest/mgba_libretro.dll.zip"
    raise RuntimeError(f"Unsupported OS for auto-fetching mgba_libretro: {sys_name}/{machine}")


def fetch_mgba_core(target_dir: str | Path = "./cores") -> Path:
    dest_dir = Path(target_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    fname = default_core_filename()
    out_path = dest_dir / fname
    if out_path.is_file():
        return out_path

    url = resolve_buildbot_url()
    print(f"Downloading mGBA Libretro core from {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "pokemon-firered-studio/0.1"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        zip_bytes = resp.read()

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        member = next((m for m in zf.namelist() if m.endswith(fname)), None)
        if member is None:
            raise RuntimeError(f"Archive from {url} did not contain {fname}")
        out_path.write_bytes(zf.read(member))
    print(f"Saved mGBA core to {out_path.resolve()} ({out_path.stat().st_size:,} bytes)")
    return out_path


if __name__ == "__main__":
    try:
        path = fetch_mgba_core()
        print(f"Ready: {path}")
    except Exception as exc:
        print(f"Failed to fetch mgba_libretro core: {exc}", file=sys.stderr)
        sys.exit(1)
