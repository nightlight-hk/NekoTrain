#!/usr/bin/env python3
"""Colab remote training script for NekoChess NNUE (streamed live via local_train.py).

Features:
- GPU-aware defaults for A100/H100 (1..640), L4/G4 (1..320), T4 high-mem (1..160).
- Full env-var override support for Phase 1 continuation chunks and Phase 2 specialization.
- Optional checkpoint resume from /content/resume_ckpt.tar.gz.
- Parallel Stockfish .binpack download with resume + b'BINP' magic check.
- ANSI-clean live progress streamed to stdout AND written to /content/train.log.
- Atomic /content/latest.neko + /content/latest_ckpt.tar.gz + /content/LATEST_SB
  exports every SAVE_RATE superbatches so local_train.py backs them up safely over HTTP.
- On exit 0: exports /content/final.neko + /content/final_ckpt.tar.gz + /content/DONE.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WORK = Path("/content/work")
BULLET_DIR = Path("/content/bullet")
TRAINER_DIR = Path("/content/neko_trainer")
DATA_DIR = Path("/content/data")
CKPT_DIR = Path("/content/checkpoints")
RESUME_MANIFEST = Path("/content/resume_manifest.json")
RESUME_TAR = Path("/content/resume_ckpt.tar.gz")
RESUME_DIR = Path("/content/resume_ckpt")
BUNDLE = Path("/content/train_bundle.tar.gz")
TRAIN_LOG = Path("/content/train.log")
LATEST_SB_FILE = Path("/content/LATEST_SB")
DONE_FILE = Path("/content/DONE")
ENV_FILE = Path("/content/train_env.json")

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

CORE_DATASETS = [
    (
        "dfrc_n5000.binpack",
        "https://huggingface.co/datasets/official-stockfish/master-binpacks/resolve/main/dfrc_n5000.binpack",
        30_000_000_000,
    ),
    (
        "test80.binpack",
        "https://huggingface.co/datasets/official-stockfish/master-binpacks/resolve/main/test80-2022-08-aug-16tb7p.v6-dd.min.binpack",
        9_000_000_000,
    ),
]
LC0_T90_DATASET = (
    "test90.binpack",
    "https://huggingface.co/datasets/xushawn/t90-binpacks-raw/resolve/main/test90-2025-septonov-69gb6p.binpack",
    30_000_000_000,
)
BT6_DATASETS = [
    (
        "bt6_2024_01.binpack",
        "https://huggingface.co/datasets/xushawn/train-binpacks-bt6/resolve/main/test80-2024-01-jan-2tb7p.min-v2.v6.relabel-BT6-1024x24x32h-swa-7000000.binpack",
        8_900_000_000,
    ),
    (
        "bt6_2024_02.binpack",
        "https://huggingface.co/datasets/xushawn/train-binpacks-bt6/resolve/main/test80-2024-02-feb-2tb7p.min-v2.v6.relabel-BT6-1024x24x32h-swa-7000000.binpack",
        8_000_000_000,
    ),
    (
        "bt6_2023_12.binpack",
        "https://huggingface.co/datasets/xushawn/train-binpacks-bt6/resolve/main/test80-2023-12-dec-2tb7p.min-v2.v6.relabel-BT6-1024x24x32h-swa-7000000.binpack",
        7_700_000_000,
    ),
    (
        "wrongIsRight.binpack",
        "https://huggingface.co/datasets/official-stockfish/master-binpacks/resolve/main/wrongIsRight_nodes5000pv2.binpack",
        7_300_000_000,
    ),
    (
        "test80.binpack",
        "https://huggingface.co/datasets/official-stockfish/master-binpacks/resolve/main/test80-2022-08-aug-16tb7p.v6-dd.min.binpack",
        10_700_000_000,
    ),
]
V3_DATASETS = [
    CORE_DATASETS[0],   # dfrc_n5000.binpack (~31.0 GB, ODbL)
    BT6_DATASETS[4],    # test80.binpack (~10.7 GB, ODbL)
    BT6_DATASETS[3],    # wrongIsRight.binpack (~7.3 GB, ODbL)
    BT6_DATASETS[0],    # bt6_2024_01.binpack (~8.9 GB, ODbL)
]
V3_PHASE2_XL_DATASETS = [
    (
        "test80_2024_03.binpack",
        "https://huggingface.co/datasets/linrock/test80-2024/resolve/main/test80-2024-03-mar-2tb7p.min-v2.v6.binpack.zst",
        8_700_000_000,
    ),
    (
        "test80_2024_04.binpack",
        "https://huggingface.co/datasets/linrock/test80-2024/resolve/main/test80-2024-04-apr-2tb7p.min-v2.v6.binpack.zst",
        12_300_000_000,
    ),
    (
        "test80_2024_05.binpack",
        "https://huggingface.co/datasets/linrock/test80-2024/resolve/main/test80-2024-05-may-2tb7p.min-v2.v6.binpack.zst",
        8_800_000_000,
    ),
    (
        "test80_2024_06.binpack",
        "https://huggingface.co/datasets/linrock/test80-2024/resolve/main/test80-2024-06-jun-2tb7p.min-v2.v6.binpack.zst",
        7_900_000_000,
    ),
    BT6_DATASETS[4],    # test80.binpack (2022-08-aug, ~10.8 GB, ODbL)
    (
        "nodes5000pv2_UHO.binpack",
        "https://huggingface.co/datasets/official-stockfish/master-binpacks/resolve/main/nodes5000pv2_UHO.binpack",
        40_000_000_000,
    ),
    CORE_DATASETS[0],   # dfrc_n5000.binpack (~37.5 GB, ODbL)
]
V3_PHASE2_XL_B_DATASETS = [
    (
        "test80_2024_01.binpack",
        "https://huggingface.co/datasets/linrock/test80-2024/resolve/main/test80-2024-01-jan-2tb7p.min-v2.v6.binpack.zst",
        7_500_000_000,
    ),
    (
        "test80_2024_02.binpack",
        "https://huggingface.co/datasets/linrock/test80-2024/resolve/main/test80-2024-02-feb-2tb7p.min-v2.v6.binpack.zst",
        6_800_000_000,
    ),
    (
        "test80_2023_12.binpack",
        "https://huggingface.co/datasets/linrock/test80-2023/resolve/main/test80-2023-12-dec-2tb7p.min-v2.v6.binpack.zst",
        6_500_000_000,
    ),
    (
        "test80_2023_11.binpack",
        "https://huggingface.co/datasets/linrock/test80-2023/resolve/main/test80-2023-11-nov-2tb7p.min-v2.v6.binpack.zst",
        5_800_000_000,
    ),
    (
        "test80_2023_10.binpack",
        "https://huggingface.co/datasets/linrock/test80-2023/resolve/main/test80-2023-10-oct-2tb7p.min-v2.v6.binpack.zst",
        6_500_000_000,
    ),
    (
        "test80_2023_09.binpack",
        "https://huggingface.co/datasets/linrock/test80-2023/resolve/main/test80-2023-09-sep-2tb7p.min-v2.v6.binpack.zst",
        7_000_000_000,
    ),
    BT6_DATASETS[3],    # wrongIsRight.binpack (~7.32 GB, ODbL)
    (
        "multinet_pv2_diff100_n5000.binpack",
        "https://huggingface.co/datasets/official-stockfish/master-binpacks/resolve/main/multinet_pv-2_diff-100_nodes-5000.binpack",
        26_000_000_000,
    ),
    (
        "data_pv2_diff100_n5000.binpack",
        "https://huggingface.co/datasets/official-stockfish/master-binpacks/resolve/main/data_pv-2_diff-100_nodes-5000.binpack",
        30_000_000_000,
    ),
    CORE_DATASETS[0],   # dfrc_n5000.binpack (~37.48 GB, ODbL)
]


def get_mix_config(data_mix: str):
    """Return (datasets, data_specs_str, is_phase3, min_disk_gib) for a named mix."""
    mix = data_mix.lower()
    use_t90 = mix in ("phase1_diverse", "phase2_diverse") or "test90" in mix
    is_phase3 = mix.startswith("phase3") or "selfplay.data" in mix

    if mix == "v3_phase1":
        specs = (
            f"{DATA_DIR / 'dfrc_n5000.binpack'}:0.50,"
            f"{DATA_DIR / 'test80.binpack'}:0.20,"
            f"{DATA_DIR / 'wrongIsRight.binpack'}:0.20,"
            f"{DATA_DIR / 'bt6_2024_01.binpack'}:0.10"
        )
        return V3_DATASETS, specs, False, 65.0
    if mix == "v3_phase2":
        specs = (
            f"{DATA_DIR / 'test80.binpack'}:0.45,"
            f"{DATA_DIR / 'wrongIsRight.binpack'}:0.25,"
            f"{DATA_DIR / 'dfrc_n5000.binpack'}:0.15,"
            f"{DATA_DIR / 'bt6_2024_01.binpack'}:0.10,"
            f"{DATA_DIR / 'selfplay.data'}:0.05"
        )
        return V3_DATASETS, specs, True, 72.0
    if mix == "v3_phase2_xl":
        specs = (
            f"{DATA_DIR / 'test80_2024_03.binpack'}:0.15,"
            f"{DATA_DIR / 'test80_2024_04.binpack'}:0.20,"
            f"{DATA_DIR / 'test80_2024_05.binpack'}:0.15,"
            f"{DATA_DIR / 'test80_2024_06.binpack'}:0.15,"
            f"{DATA_DIR / 'test80.binpack'}:0.10,"
            f"{DATA_DIR / 'nodes5000pv2_UHO.binpack'}:0.15,"
            f"{DATA_DIR / 'dfrc_n5000.binpack'}:0.10"
        )
        return V3_PHASE2_XL_DATASETS, specs, False, 155.0
    if mix == "v3_phase2_xl_b":
        specs = (
            f"{DATA_DIR / 'data_pv2_diff100_n5000.binpack'}:0.22,"
            f"{DATA_DIR / 'multinet_pv2_diff100_n5000.binpack'}:0.18,"
            f"{DATA_DIR / 'test80_2024_01.binpack'}:0.08,"
            f"{DATA_DIR / 'test80_2024_02.binpack'}:0.08,"
            f"{DATA_DIR / 'test80_2023_12.binpack'}:0.08,"
            f"{DATA_DIR / 'test80_2023_11.binpack'}:0.07,"
            f"{DATA_DIR / 'test80_2023_10.binpack'}:0.07,"
            f"{DATA_DIR / 'test80_2023_09.binpack'}:0.07,"
            f"{DATA_DIR / 'wrongIsRight.binpack'}:0.05,"
            f"{DATA_DIR / 'dfrc_n5000.binpack'}:0.10"
        )
        return V3_PHASE2_XL_B_DATASETS, specs, False, 170.0

    if mix == "phase3_bt6":
        datasets = BT6_DATASETS
        specs = (
            f"{DATA_DIR / 'bt6_2024_01.binpack'}:0.20,"
            f"{DATA_DIR / 'bt6_2024_02.binpack'}:0.20,"
            f"{DATA_DIR / 'bt6_2023_12.binpack'}:0.20,"
            f"{DATA_DIR / 'wrongIsRight.binpack'}:0.15,"
            f"{DATA_DIR / 'test80.binpack'}:0.15,"
            f"{DATA_DIR / 'selfplay.data'}:0.10"
        )
        return datasets, specs, True, 58.0
    if mix == "phase3":
        specs = (
            f"{DATA_DIR / 'selfplay.data'}:0.55,"
            f"{DATA_DIR / 'test80.binpack'}:0.35,"
            f"{DATA_DIR / 'dfrc_n5000.binpack'}:0.10"
        )
        return CORE_DATASETS, specs, True, 62.0
    if mix == "phase3_selfplay_only":
        return [], f"{DATA_DIR / 'selfplay.data'}:1.0", True, 20.0
    if mix == "phase1_diverse":
        specs = (
            f"{DATA_DIR / 'dfrc_n5000.binpack'}:0.50,"
            f"{DATA_DIR / 'test90.binpack'}:0.30,"
            f"{DATA_DIR / 'test80.binpack'}:0.20"
        )
        return CORE_DATASETS + [LC0_T90_DATASET], specs, False, 52.0
    if mix == "phase2_diverse":
        specs = (
            f"{DATA_DIR / 'test90.binpack'}:0.45,"
            f"{DATA_DIR / 'test80.binpack'}:0.35,"
            f"{DATA_DIR / 'dfrc_n5000.binpack'}:0.20"
        )
        return CORE_DATASETS + [LC0_T90_DATASET], specs, False, 52.0
    if mix == "phase2":
        specs = f"{DATA_DIR / 'dfrc_n5000.binpack'}:0.20,{DATA_DIR / 'test80.binpack'}:0.80"
        return CORE_DATASETS, specs, False, 52.0
    if ":" in data_mix:
        datasets = CORE_DATASETS + ([LC0_T90_DATASET] if use_t90 else [])
        min_disk = 62.0 if is_phase3 else 52.0
        return datasets, data_mix, is_phase3, min_disk
    specs = f"{DATA_DIR / 'dfrc_n5000.binpack'}:0.75,{DATA_DIR / 'test80.binpack'}:0.25"
    return CORE_DATASETS, specs, False, 52.0


def strip_ansi(s: str) -> str:
    return ANSI_RE.sub("", s)


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def env_opt(name: str, default=None):
    v = os.environ.get(name, "").strip()
    return v if v else default


def load_env_file(path: Path = ENV_FILE) -> int:
    """Load JSON KEY->VALUE overrides from path into os.environ."""
    if not path.exists():
        return 0
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(raw).__name__}")
    for k, v in raw.items():
        os.environ[str(k)] = str(v)
    return len(raw)


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def resolve_selfplay_url() -> str | None:
    url = env_opt("SELFPLAY_URL")
    if url:
        return url
    gid = env_opt("SELFPLAY_GDRIVE_ID")
    if gid:
        return f"https://drive.usercontent.google.com/download?id={gid}&export=download&confirm=t"
    return None


def detect_selfplay_format(url: str) -> str:
    explicit = env_opt("SELFPLAY_FORMAT", "").lower()
    if explicit in ("zst", "gz", "raw"):
        return explicit
    if explicit:
        raise ValueError(f"Unsupported SELFPLAY_FORMAT={explicit!r} (expected zst, gz, or raw)")
    lower = url.lower()
    if ".zst" in lower:
        return "zst"
    if ".gz" in lower:
        return "gz"
    if env_opt("SELFPLAY_GDRIVE_ID"):
        return "zst"
    return "raw"


def verify_magic_and_size(path: Path, fmt: str, min_bytes: int):
    sz = path.stat().st_size
    if sz < min_bytes:
        raise RuntimeError(f"{path.name} too small: {sz:,} bytes < {min_bytes:,}")
    if fmt == "zst":
        with path.open("rb") as f:
            magic = f.read(4)
        if magic != b"\x28\xb5\x2f\xfd":
            raise RuntimeError(f"{path.name} bad zstd magic: {magic!r}")
    elif fmt == "gz":
        with path.open("rb") as f:
            magic = f.read(2)
        if magic != b"\x1f\x8b":
            raise RuntimeError(f"{path.name} bad gzip magic: {magic!r}")


def verify_selfplay_data(path: Path, expected_sha256: str | None = None) -> int:
    sz = path.stat().st_size
    if sz <= 0 or sz % 32 != 0:
        raise RuntimeError(f"Invalid selfplay .data file {path}: size={sz:,} (must be > 0 and divisible by 32)")
    if expected_sha256:
        got = sha256_file(path)
        if got.lower() != expected_sha256.lower():
            raise RuntimeError(f"Selfplay raw SHA-256 mismatch: got {got}, expected {expected_sha256}")
    return sz // 32


def check_free_disk_gib(target: Path, min_gib: float):
    free_bytes = shutil.disk_usage(target).free
    free_gib = free_bytes / (1024 ** 3)
    print(f"[DISK] {target} free={free_gib:.2f} GiB (required >= {min_gib:.1f} GiB)", flush=True)
    if free_gib < min_gib:
        raise RuntimeError(f"Insufficient disk space on {target}: {free_gib:.2f} GiB < {min_gib:.1f} GiB required")


def prepare_selfplay_dataset(url: str) -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    final_data = DATA_DIR / "selfplay.data"
    raw_sha = env_opt("SELFPLAY_RAW_SHA256")
    comp_sha = env_opt("SELFPLAY_SHA256")
    min_bytes = int(env_opt("SELFPLAY_MIN_BYTES", "1000000"))

    if final_data.exists() and final_data.stat().st_size > 0 and final_data.stat().st_size % 32 == 0:
        if not raw_sha or sha256_file(final_data).lower() == raw_sha.lower():
            recs = final_data.stat().st_size // 32
            print(f"[SP-DL] SKIP existing {final_data} ({recs:,} records, {final_data.stat().st_size / 1e9:.2f} GB)", flush=True)
            return final_data
        print(f"[SP-DL] Existing {final_data} failed SHA-256 check; re-downloading...", flush=True)

    fmt = detect_selfplay_format(url)
    ext = {"zst": ".zst", "gz": ".gz", "raw": ""}[fmt]
    part_path = DATA_DIR / f"selfplay.data{ext}.part"
    dl_path = DATA_DIR / f"selfplay.data{ext}"
    tmp_data = DATA_DIR / "selfplay.data.tmp"

    t0 = time.time()
    print(f"[SP-DL] Downloading self-play ({fmt}) from {url}...", flush=True)
    cmd = ["curl", "-sSL", "--fail", "--retry", "5", "--retry-delay", "5", "-C", "-", "-o", str(part_path), url]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    while proc.poll() is None:
        time.sleep(10)
        sz = part_path.stat().st_size if part_path.exists() else 0
        print(f"[SP-DL] {time.time() - t0:.0f}s downloaded={sz / 1e9:.2f}GB", flush=True)
    _, stderr = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"Selfplay download failed (rc={proc.returncode}): {stderr[-500:]}")

    os.replace(part_path, dl_path)
    verify_magic_and_size(dl_path, fmt, min_bytes)
    if comp_sha:
        print("[SP-DL] Verifying downloaded SHA-256...", flush=True)
        got_sha = sha256_file(dl_path)
        if got_sha.lower() != comp_sha.lower():
            raise RuntimeError(f"Selfplay SHA-256 mismatch: got {got_sha}, expected {comp_sha}")
        print(f"[SP-DL] Download SHA-256 verified OK ({got_sha[:16]}...)", flush=True)

    tmp_data.unlink(missing_ok=True)
    if fmt == "zst":
        if shutil.which("zstd") is None:
            run_step("apt-get update -qq && apt-get install -y -qq zstd", "zstd_install", interval=5.0)
        print(f"[SP-DL] Decompressing {dl_path.name} -> {tmp_data.name} (multi-threaded, removing archive)...", flush=True)
        subprocess.run(["zstd", "-d", "-T0", "-f", "--rm", str(dl_path), "-o", str(tmp_data)], check=True)
    elif fmt == "gz":
        print(f"[SP-DL] Decompressing {dl_path.name} -> {tmp_data.name}...", flush=True)
        with tmp_data.open("wb") as out_f:
            subprocess.run(["gzip", "-dc", str(dl_path)], stdout=out_f, check=True)
        dl_path.unlink(missing_ok=True)
    else:
        os.replace(dl_path, tmp_data)

    print("[SP-DL] Verifying extracted selfplay.data...", flush=True)
    recs = verify_selfplay_data(tmp_data, raw_sha)
    os.replace(tmp_data, final_data)
    print(
        f"[SP-DL DONE] {time.time() - t0:.1f}s -> {final_data} "
        f"({final_data.stat().st_size:,} B, {recs:,} records)",
        flush=True,
    )
    return final_data


def run_step(cmd: str, label: str, env=None, cwd=None, interval: float = 10.0) -> str:
    print(f"\n$ {cmd}", flush=True)
    log_path = Path(f"/content/_setup_{label}.log")
    t0 = time.time()
    with log_path.open("wb") as lf:
        proc = subprocess.Popen(cmd, shell=True, env=env, cwd=cwd, stdout=lf, stderr=subprocess.STDOUT)
        while proc.poll() is None:
            time.sleep(interval)
            sz = log_path.stat().st_size if log_path.exists() else 0
            print(f"[SETUP:{label}] elapsed={time.time() - t0:.0f}s log={sz:,}B", flush=True)
    text = log_path.read_text(errors="replace")
    if proc.returncode != 0:
        print(text[-3000:], flush=True)
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {cmd}")
    tail = "\n".join(text.splitlines()[-5:])
    if tail:
        print(tail, flush=True)
    return text


def download_one(item):
    fname, url, min_bytes = item
    dst = DATA_DIR / fname
    tmp = DATA_DIR / f"{fname}.part"
    if dst.exists() and dst.stat().st_size >= min_bytes:
        with dst.open("rb") as f:
            if f.read(4) == b"BINP":
                return fname, dst.stat().st_size, "SKIP"
    if url.lower().endswith(".zst") and fname.endswith(".binpack"):
        zst_part = DATA_DIR / f"{fname}.zst.part"
        zst_dst = DATA_DIR / f"{fname}.zst"
        cmd = f"curl -sSL --fail --retry 5 --retry-delay 5 -C - -o '{zst_part}' '{url}'"
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"Download failed for {fname} (rc={r.returncode}): {r.stderr[-500:]}")
        with zst_part.open("rb") as f:
            zmagic = f.read(4)
        if zmagic != b"\x28\xb5\x2f\xfd":
            raise RuntimeError(f"{fname} bad zstd magic: {zmagic!r}")
        os.replace(zst_part, zst_dst)
        tmp.unlink(missing_ok=True)
        subprocess.run(
            ["zstd", "-d", "-T4", "-f", "--rm", str(zst_dst), "-o", str(tmp)],
            check=True,
        )
    else:
        cmd = f"curl -sSL --fail --retry 5 --retry-delay 5 -C - -o '{tmp}' '{url}'"
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"Download failed for {fname} (rc={r.returncode}): {r.stderr[-500:]}")
    sz = tmp.stat().st_size
    if sz < min_bytes:
        raise RuntimeError(f"{fname} too small: {sz:,} bytes < {min_bytes:,}")
    with tmp.open("rb") as f:
        magic = f.read(4)
    if magic != b"BINP":
        raise RuntimeError(f"{fname} bad magic: {magic!r}")
    os.replace(tmp, dst)
    return fname, sz, "OK"


def download_datasets(datasets):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if any(url.lower().endswith(".zst") for _, url, _ in datasets) and shutil.which("zstd") is None:
        run_step("apt-get update -qq && apt-get install -y -qq zstd", "zstd_install", interval=5.0)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=min(4, len(datasets))) as ex:
        futs = [ex.submit(download_one, item) for item in datasets]
        while not all(f.done() for f in futs):
            time.sleep(10)
            parts = []
            for fname, _, _ in datasets:
                pf = DATA_DIR / fname
                pp = DATA_DIR / f"{fname}.part"
                zp = DATA_DIR / f"{fname}.zst"
                zpp = DATA_DIR / f"{fname}.zst.part"
                if pf.exists():
                    parts.append(f"{fname}={pf.stat().st_size / 1e9:.2f}GB")
                elif pp.exists():
                    parts.append(f"{fname}={pp.stat().st_size / 1e9:.2f}GB(dec)")
                elif zp.exists():
                    parts.append(f"{fname}={zp.stat().st_size / 1e9:.2f}GB(zst)")
                elif zpp.exists():
                    parts.append(f"{fname}={zpp.stat().st_size / 1e9:.2f}GB(zst)")
                else:
                    parts.append(f"{fname}=0.00GB")
            print(f"[DL] {time.time() - t0:.0f}s " + " ".join(parts), flush=True)
        results = [f.result() for f in futs]
    print(f"[DL DONE] {time.time() - t0:.1f}s -> {results}", flush=True)


def atomic_write_text(path: Path, text: str):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def export_checkpoint(sb_dir: Path, sb: int, is_final: bool = False, hl_size: int = 1024):
    qbin = sb_dir / "quantised.bin"
    if not qbin.exists():
        print(f"[EXPORT WARN] Missing {qbin}", flush=True)
        return
    neko_dst = Path("/content/final.neko") if is_final else Path("/content/latest.neko")
    neko_tmp = neko_dst.with_suffix(".neko.tmp")
    r = subprocess.run(
        ["python3", str(WORK / "export_neko.py"), "--hidden-size", str(hl_size), str(qbin), str(neko_tmp)],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        print(f"[EXPORT WARN] sb={sb}: {r.stdout} {r.stderr}", flush=True)
    else:
        os.replace(neko_tmp, neko_dst)
        print(f"[EXPORT] {r.stdout.strip()}", flush=True)

    tgz_dst = Path("/content/final_ckpt.tar.gz") if is_final else Path("/content/latest_ckpt.tar.gz")
    tgz_tmp = tgz_dst.with_suffix(".gz.tmp")
    subprocess.run(
        ["tar", "--exclude=raw.bin", "-I", "gzip -1", "-cf", str(tgz_tmp), "-C", str(sb_dir.parent), sb_dir.name],
        check=True,
    )
    os.replace(tgz_tmp, tgz_dst)
    if not is_final:
        atomic_write_text(LATEST_SB_FILE, str(sb))
    print(f"[CKPT] Packed {tgz_dst} ({tgz_dst.stat().st_size / 1e6:.1f} MB) for sb={sb}", flush=True)


def reassemble_and_verify_resume() -> str:
    """Reassemble chunked resume upload (if manifest exists), verify SHA-256 & optimiser files."""
    if RESUME_MANIFEST.exists():
        manifest = json.loads(RESUME_MANIFEST.read_text(encoding="utf-8"))
        parts = manifest["parts"]
        expected_sha = manifest["sha256"]
        expected_size = int(manifest["size"])
        print(f"[RESUME] Reassembling {len(parts)} chunk(s) ({expected_size / 1e6:.1f} MB)...", flush=True)
        sha = hashlib.sha256()
        written = 0
        with RESUME_TAR.open("wb") as out_f:
            for pname in parts:
                ppath = Path("/content") / pname
                if not ppath.exists():
                    raise RuntimeError(f"Missing resume chunk: {ppath}")
                data = ppath.read_bytes()
                out_f.write(data)
                sha.update(data)
                written += len(data)
        if written != expected_size:
            raise RuntimeError(f"Resume size mismatch: got {written:,}, expected {expected_size:,}")
        got_sha = sha.hexdigest()
        if got_sha != expected_sha:
            raise RuntimeError(f"Resume SHA-256 mismatch: got {got_sha}, expected {expected_sha}")
        for pname in parts:
            (Path("/content") / pname).unlink(missing_ok=True)
        RESUME_MANIFEST.unlink(missing_ok=True)
        print(f"[RESUME] SHA-256 verified OK ({got_sha[:16]}...)", flush=True)

    if not RESUME_TAR.exists():
        return ""
    if RESUME_DIR.exists():
        shutil.rmtree(RESUME_DIR)
    RESUME_DIR.mkdir(parents=True, exist_ok=True)
    with tarfile.open(RESUME_TAR, "r:gz") as tf:
        tf.extractall(RESUME_DIR, filter="data")
    opt_dir = None
    for cand in RESUME_DIR.rglob("optimiser_state"):
        if cand.is_dir():
            opt_dir = cand
            break
    if opt_dir is None:
        raise RuntimeError(f"No optimiser_state/ directory found inside {RESUME_TAR}")
    for fname in ("weights.bin", "momentum.bin", "velocity.bin"):
        fp = opt_dir / fname
        if not fp.exists() or fp.stat().st_size <= 1_000_000:
            sz = fp.stat().st_size if fp.exists() else 0
            raise RuntimeError(f"Invalid resume file {fp} (size={sz:,} bytes; expected > 1,000,000)")
    print(f"[RESUME] Verified checkpoint ready at {opt_dir.parent}", flush=True)
    return str(opt_dir.parent)


def main():
    loaded_env = load_env_file()
    DONE_FILE.unlink(missing_ok=True)
    LATEST_SB_FILE.unlink(missing_ok=True)
    if loaded_env:
        print(f"[ENV] Loaded {loaded_env} variable(s) from {ENV_FILE}", flush=True)
    print("=== 1. HARDWARE PROBE ===", flush=True)
    gpu_info = run_step("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", "gpu", interval=2.0).strip()
    run_step("df -h /content && free -h && nproc", "sys", interval=2.0)
    ncpu = os.cpu_count() or 4
    print(f"GPU={gpu_info} | CPUs={ncpu}", flush=True)

    print("\n=== 2. UNPACK BUNDLE & VERIFY RESUME (FAIL-FAST) ===", flush=True)
    if not BUNDLE.exists():
        raise FileNotFoundError(f"Missing {BUNDLE}")
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True, exist_ok=True)
    with tarfile.open(BUNDLE, "r:gz") as tf:
        tf.extractall(WORK, filter="data")
    resume_path = reassemble_and_verify_resume()

    print("\n=== 3. RUST BUILD & PARALLEL DATASET STAGING (NVMe) ===", flush=True)
    data_mix = env_opt("DATA_MIX", "phase1")
    datasets, data_specs, is_phase3, min_disk_gib = get_mix_config(data_mix)
    sp_url = resolve_selfplay_url()
    existing_sp = DATA_DIR / "selfplay.data"

    if is_phase3 and not sp_url and not existing_sp.exists():
        raise RuntimeError(
            f"DATA_MIX={data_mix!r} requires SELFPLAY_GDRIVE_ID, SELFPLAY_URL, or existing {existing_sp}"
        )
    check_free_disk_gib(Path("/content"), min_disk_gib)

    def stage_all_data():
        if is_phase3:
            if sp_url:
                prepare_selfplay_dataset(sp_url)
            else:
                recs = verify_selfplay_data(existing_sp, env_opt("SELFPLAY_RAW_SHA256"))
                print(f"[SP-DL] Using existing {existing_sp} ({recs:,} records)", flush=True)
        if datasets:
            download_datasets(datasets)

    with ThreadPoolExecutor(max_workers=1) as dl_ex:
        dl_future = dl_ex.submit(stage_all_data)

        env = os.environ.copy()
        cargo_bin = Path.home() / ".cargo" / "bin"
        env["PATH"] = f"{cargo_bin}:{env.get('PATH', '')}"
        if not (cargo_bin / "cargo").exists() and shutil.which("cargo") is None:
            run_step(
                "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal",
                "rustup",
                env=env,
            )
        if not BULLET_DIR.exists():
            run_step(f"git clone --depth 1 https://github.com/jw1912/bullet.git {BULLET_DIR}", "clone", env=env)

        (TRAINER_DIR / "src").mkdir(parents=True, exist_ok=True)
        cargo_toml = """[package]
name = "neko_trainer"
version = "0.1.0"
edition = "2024"

[dependencies]
bullet_lib = { path = "/content/bullet/crates/bullet_lib", features = ["cuda"] }
bullet-trainer = { path = "/content/bullet/crates/trainer", features = ["cuda"] }
bulletformat = "1.8.0"
sfbinpack = "0.6.4"

[profile.release]
opt-level = 3
lto = "thin"
codegen-units = 1
"""
        (TRAINER_DIR / "Cargo.toml").write_text(cargo_toml)
        shutil.copy2(WORK / "train_neko.rs", TRAINER_DIR / "src" / "main.rs")
        if Path("/usr/local/cuda").exists() and "CUDA_PATH" not in env:
            env["CUDA_PATH"] = "/usr/local/cuda"
        existing_rf = env.get("RUSTFLAGS", "").strip()
        env["RUSTFLAGS"] = f"{existing_rf} -C target-cpu=native".strip()
        t_b0 = time.time()
        run_step("cargo build --release", "cargo", env=env, cwd=TRAINER_DIR)
        print(f"[BUILD] finished in {time.time() - t_b0:.1f}s", flush=True)

        print("\n=== 4. WAITING FOR DATASET STAGING ===", flush=True)
        dl_future.result()
    run_step("df -h /content", "df", interval=2.0)

    print("\n=== 5. CONFIGURE TRAINING ===", flush=True)

    gpu_upper = gpu_info.upper()
    m_vram = re.search(r"(\d+)\s*MiB", gpu_info, re.IGNORECASE)
    vram_mib = int(m_vram.group(1)) if m_vram else 0

    hl_size = int(env_opt("HL_SIZE", "1024"))
    if any(k in gpu_upper for k in ("A100", "H100", "RTX PRO")) or ("G4" in gpu_upper and vram_mib >= 40000):
        def_start, def_end, def_final = 1, 640, 640
        def_wdl_s, def_wdl_e = 0.25, 0.50
    elif "L4" in gpu_upper or "G4" in gpu_upper:
        def_start, def_end, def_final = 1, 320, 640
        def_wdl_s, def_wdl_e = 0.25, 0.375
    elif "T4" in gpu_upper:
        if ncpu < 4:
            raise RuntimeError(f"T4 VM has only {ncpu} vCPUs (< 4); refusing to run CPU-bottlenecked")
        if hl_size >= 2048:
            def_start, def_end, def_final = 1, 120, 640
            def_wdl_s, def_wdl_e = 0.25, 0.2969
        else:
            def_start, def_end, def_final = 1, 160, 640
            def_wdl_s, def_wdl_e = 0.25, 0.3125
    else:
        raise RuntimeError(f"Unexpected GPU: {gpu_info}")

    net_id = env_opt("NET_ID", "nekochess_phase1")
    start_sb = int(env_opt("START_SB", def_start))
    end_sb = int(env_opt("END_SB", def_end))
    final_sb = int(env_opt("FINAL_SB", def_final))
    init_lr = env_opt("INIT_LR", "0.001")
    final_lr = env_opt("FINAL_LR", "0.0001")
    wdl_start = env_opt("WDL_START", str(def_wdl_s))
    wdl_end = env_opt("WDL_END", str(def_wdl_e))
    save_rate = int(env_opt("SAVE_RATE", 20))
    batch_size = env_opt("BATCH_SIZE", "16384")
    batches_per_sb = env_opt("BATCHES_PER_SB", "6104")

    threads = max(4, min(12, ncpu))
    buf_mb = int(env_opt("BUF_MB", "256"))
    batch_queue_size = env_opt("BATCH_QUEUE_SIZE", "128")

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    DONE_FILE.unlink(missing_ok=True)
    LATEST_SB_FILE.unlink(missing_ok=True)

    train_env = env.copy()
    train_env.update({
        "DATA_SPECS": data_specs,
        "NET_ID": net_id,
        "OUT_DIR": str(CKPT_DIR),
        "HL_SIZE": str(hl_size),
        "BATCH_SIZE": str(batch_size),
        "BATCHES_PER_SB": str(batches_per_sb),
        "START_SB": str(start_sb),
        "END_SB": str(end_sb),
        "FINAL_SB": str(final_sb),
        "INIT_LR": str(init_lr),
        "FINAL_LR": str(final_lr),
        "WDL_START": str(wdl_start),
        "WDL_END": str(wdl_end),
        "SAVE_RATE": str(save_rate),
        "THREADS": str(threads),
        "BUF_MB": str(buf_mb),
        "BATCH_QUEUE_SIZE": str(batch_queue_size),
        "EVAL_FENS": "1",
    })
    if resume_path:
        train_env["RESUME_PATH"] = resume_path

    print(
        f"NET_ID={net_id} HL={hl_size} GPU={gpu_info} THREADS={threads} BUF_MB={buf_mb} Q={batch_queue_size} "
        f"SB={start_sb}..{end_sb}/{final_sb} LR={init_lr}->{final_lr} "
        f"WDL={wdl_start}->{wdl_end} SAVE_RATE={save_rate} MIX={data_mix}",
        flush=True,
    )
    if resume_path:
        print(f"RESUME_PATH={resume_path}", flush=True)

    print("\n=== 6. TRAINING ===", flush=True)
    saved_re = re.compile(rf"Saved \[{re.escape(net_id)}-(\d+)\]")
    exported_sbs = set()
    pending_export = None
    gpu_probed = False
    last_hb = time.time()
    last_prog = ""
    buf = ""

    with ThreadPoolExecutor(max_workers=1) as export_ex, TRAIN_LOG.open("w", encoding="utf-8", buffering=1) as lf:
        lf.write(f"[{utc_now()}] Starting neko_trainer {net_id} SB={start_sb}..{end_sb}/{final_sb}...\n")
        proc = subprocess.Popen(
            [str(TRAINER_DIR / "target/release/neko_trainer")],
            env=train_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
        )
        fd = proc.stdout.fileno()
        os.set_blocking(fd, False)

        while True:
            try:
                chunk = os.read(fd, 8192)
            except BlockingIOError:
                chunk = b""

            if chunk:
                buf += strip_ansi(chunk.decode("utf-8", errors="replace"))
                parts = re.split(r"[\r\n]+", buf)
                buf = parts[-1]
                for ln in parts[:-1]:
                    s = ln.strip()
                    if not s:
                        continue
                    lf.write(f"[{utc_now()}] {s}\n")
                    if "superbatch " in s and "[" in s:
                        last_prog = s
                    if any(k in s for k in [
                        "Loaded ", "Training on ", "Net Name", "Batch Size",
                        "Positions / Superbatch", "Start Superbatch", "End Superbatch",
                        "WDL Scheduler", "LR Scheduler", "Threads", "LR dropped",
                        "Estimated time remaining", "Saved [", "Total Training Time",
                        "EVAL_CHECK|", "Resuming checkpoint", "Error", "panic", "FATAL",
                    ]) or re.search(r"superbatch \d+\s*\|\s*time", s):
                        print(s, flush=True)
                        last_hb = time.time()

                    if not gpu_probed and f"superbatch {start_sb + 1} |" in s:
                        gpu_probed = True
                        try:
                            nv = subprocess.run(
                                ["nvidia-smi", "--query-gpu=utilization.gpu,utilization.memory,power.draw,temperature.gpu", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=10,
                            )
                            if nv.returncode == 0 and nv.stdout.strip():
                                msg = f"[GPU_UTIL] {nv.stdout.strip()}"
                                print(msg, flush=True)
                                lf.write(f"[{utc_now()}] {msg}\n")
                        except Exception:
                            pass

                    m_saved = saved_re.search(s)
                    if m_saved:
                        sb_num = int(m_saved.group(1))
                        if sb_num != end_sb and sb_num not in exported_sbs:
                            exported_sbs.add(sb_num)
                            if pending_export is not None:
                                pending_export.result()
                            pending_export = export_ex.submit(
                                export_checkpoint, CKPT_DIR / f"{net_id}-{sb_num}", sb_num, False, hl_size
                            )
            else:
                if proc.poll() is not None:
                    if buf.strip():
                        s = buf.strip()
                        lf.write(f"[{utc_now()}] {s}\n")
                        print(s, flush=True)
                    break
                time.sleep(0.5)

            if (time.time() - last_hb) >= 30.0:
                print(f"[PROGRESS] {last_prog or 'running...'}", flush=True)
                last_hb = time.time()

        rc = proc.wait()
        if pending_export is not None:
            pending_export.result()
        lf.write(f"[{utc_now()}] neko_trainer exited rc={rc}\n")

    if rc != 0:
        atomic_write_text(DONE_FILE, f"FAILED rc={rc} {utc_now()}\n")
        raise RuntimeError(f"neko_trainer failed with rc={rc}")

    final_dir = CKPT_DIR / f"{net_id}-{end_sb}"
    export_checkpoint(final_dir, end_sb, is_final=True, hl_size=hl_size)
    atomic_write_text(DONE_FILE, f"SUCCESS sb={end_sb} {utc_now()}\n")
    print(f"\n=== DONE: SUCCESS sb={end_sb} ===", flush=True)


def run_main():
    try:
        main()
    except BaseException as exc:
        traceback.print_exc()
        if not DONE_FILE.exists():
            try:
                atomic_write_text(DONE_FILE, f"FAILED {type(exc).__name__}: {exc} {utc_now()}\n")
            except Exception:
                pass
        raise SystemExit(1)


if __name__ == "__main__":
    run_main()
