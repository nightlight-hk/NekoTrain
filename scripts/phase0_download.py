#!/usr/bin/env python3
"""Colab Phase 0: Download clean official Stockfish .binpack files to Google Drive.

Because jw1912/bullet 1.0.0 includes SfBinpackLoader natively (quiet filtering in Rust RAM),
we store clean compressed .binpack files directly on Drive and stage them to /content/data/
NVMe on each GPU training session — zero wasted CPU conversion and minimal Drive footprint.
"""
import shutil
import subprocess
from pathlib import Path

DRIVE_DATA_DIR = Path("/content/drive/MyDrive/NekoChess/data")

BINPACKS = [
    ("dfrc_n5000.binpack", "https://huggingface.co/datasets/official-stockfish/master-binpacks/resolve/main/dfrc_n5000.binpack"),
    ("test80-2022-08-aug-16tb7p.v6-dd.min.binpack", "https://huggingface.co/datasets/official-stockfish/master-binpacks/resolve/main/test80-2022-08-aug-16tb7p.v6-dd.min.binpack"),
    ("nodes5000pv2_UHO.binpack", "https://huggingface.co/datasets/official-stockfish/master-binpacks/resolve/main/nodes5000pv2_UHO.binpack"),
]


def mount_drive():
    try:
        from google.colab import drive
        if not Path("/content/drive/MyDrive").exists():
            drive.mount("/content/drive")
        DRIVE_DATA_DIR.mkdir(parents=True, exist_ok=True)
        return True
    except ImportError:
        DRIVE_DATA_DIR.mkdir(parents=True, exist_ok=True)
        return False


def unassign_runtime():
    try:
        from google.colab import runtime
        print("Releasing Colab runtime...", flush=True)
        runtime.unassign()
    except Exception:
        pass


def main():
    in_colab = False
    try:
        in_colab = mount_drive()
        for fname, url in BINPACKS:
            dst = DRIVE_DATA_DIR / fname
            if dst.exists() and dst.stat().st_size > 100_000_000:
                print(f"[SKIP] {dst} ({dst.stat().st_size / 1e9:.2f} GB)", flush=True)
                continue
            tmp = Path("/content") / fname
            try:
                cmd = f"curl -L --fail --retry 3 -o '{tmp}' '{url}'"
                print(f"+ {cmd}", flush=True)
                subprocess.run(cmd, shell=True, check=True)
                shutil.move(str(tmp), str(dst))
                print(f"[DONE] {dst} ({dst.stat().st_size / 1e9:.2f} GB)", flush=True)
            finally:
                tmp.unlink(missing_ok=True)
    finally:
        if in_colab:
            unassign_runtime()


if __name__ == "__main__":
    main()
