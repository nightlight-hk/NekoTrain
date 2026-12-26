#!/usr/bin/env python3
"""Colab L4 end-to-end equivalence smoke test for NekoChess NNUE pipeline.

Verifies:
1. VM hardware (GPU, disk free, RAM, CPUs, nvcc).
2. Rust + bullet (CUDA) compilation of train_neko.rs with MixedDataLoader.
3. Clean chunk-aligned slicing of official Stockfish DFRC + T80 .binpack files.
4. 2-superbatch (64 batches) mixed training (75% DFRC / 25% T80).
5. export_neko.py conversion (incl. 64-byte trailer stripping and |l1w|<=128 check).
6. Linux compilation of NekoChess + --selftest.
7. Exact eval equivalence between bullet (Rust/CUDA) and NekoChess (C++ int16 SIMD)
   across 12 diverse FENs (mirrored/unmirrored kings, WTM/BTM, all major buckets).
"""
import os
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import time
from pathlib import Path

WORK = Path("/content/work")
BULLET_DIR = Path("/content/bullet")
TRAINER_DIR = Path("/content/neko_trainer")
DATA_DIR = Path("/content/data")
CKPT_DIR = Path("/content/checkpoints")
BUNDLE = Path("/content/smoke_bundle.tar.gz")
SLICE_BYTES = 12 * 1024 * 1024  # 12 MiB

HF_DFRC = "https://huggingface.co/datasets/official-stockfish/master-binpacks/resolve/main/dfrc_n5000.binpack"
HF_T80 = "https://huggingface.co/datasets/official-stockfish/master-binpacks/resolve/main/test80-2022-08-aug-16tb7p.v6-dd.min.binpack"

EVAL_FENS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "2kr3r/ppp2ppp/2n1bn2/3qp3/3P4/2N1BN2/PPP2PPP/2KR3R b - - 0 10",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 1",
    "2rq1rk1/pp1bppbp/2np1np1/8/3NP3/1BN1BP2/PPPQ2PP/2KR3R w - - 3 10",
    "4rrk1/pp1n1pbp/2p3p1/3pP3/3P1P2/2PB1N2/PP3QPP/R3R1K1 b - - 0 16",
    "1r3rk1/2p2ppp/p2p4/1p1Pn3/4P3/P1N2P2/1PP3PP/2KR1B1R w - - 0 20",
    "6k1/5pp1/p2p3p/1p1P4/2p1r3/P1P2P2/1P2R1PP/6K1 b - - 0 30",
    "8/2p2k2/3p4/1p1P4/4R3/2P5/5PP1/3K4 w - - 0 40",
    "8/8/4k3/3p4/3P4/4K3/5P2/8 b - - 0 50",
    "8/1k6/8/2K5/8/8/4Q3/6r1 w - - 0 60",
]


def run(cmd, env=None, cwd=None, check=True):
    print(f"\n$ {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True, env=env, cwd=cwd, check=check)
    return r


def run_capture(cmd, env=None, cwd=None):
    print(f"\n$ {cmd}", flush=True)
    proc = subprocess.Popen(
        cmd,
        shell=True,
        env=env,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    lines = []
    for line in proc.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {cmd}")
    return "".join(lines)


def count_pieces(fen: str) -> int:
    board = fen.split()[0]
    return sum(1 for ch in board if ch.isalpha())


def output_bucket(pieces: int) -> int:
    return max(0, min(7, (pieces - 2) // 4))


def download_and_align_binpack(url: str, dst: Path, nbytes: int) -> tuple[int, int]:
    tmp = dst.with_suffix(".raw")
    cmd = f"curl -sSL --fail --retry 3 -r 0-{nbytes - 1} -o '{tmp}' '{url}'"
    run(cmd)
    data = tmp.read_bytes()
    off = 0
    chunks = 0
    while off + 8 <= len(data):
        if data[off:off + 4] != b"BINP":
            break
        chunk_len = struct.unpack_from("<I", data, off + 4)[0]
        if chunk_len == 0 or off + 8 + chunk_len > len(data):
            break
        off += 8 + chunk_len
        chunks += 1
    if chunks == 0:
        raise RuntimeError(f"No complete BINP chunks found in head slice of {url}")
    dst.write_bytes(data[:off])
    tmp.unlink(missing_ok=True)
    print(f"[BINPACK] {dst.name}: kept {off:,} bytes ({chunks} intact BINP chunks)", flush=True)
    return off, chunks


def main():
    print("=== 1. HARDWARE PROBE ===", flush=True)
    run("nvidia-smi", check=False)
    run("df -h /content", check=False)
    run("free -h", check=False)
    run("nproc", check=False)
    run("nvcc --version", check=False)
    run("g++ --version | head -n 1", check=False)

    print("\n=== 2. UNPACK BUNDLE ===", flush=True)
    if not BUNDLE.exists():
        raise FileNotFoundError(f"Missing bundle: {BUNDLE}")
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True, exist_ok=True)
    with tarfile.open(BUNDLE, "r:gz") as tf:
        tf.extractall(WORK)
    run(f"ls -la {WORK} {WORK / 'src'}")

    print("\n=== 3. INSTALL RUST & CLONE BULLET ===", flush=True)
    env = os.environ.copy()
    cargo_bin = Path.home() / ".cargo" / "bin"
    env["PATH"] = f"{cargo_bin}:{env.get('PATH', '')}"
    if not (cargo_bin / "cargo").exists() and shutil.which("cargo") is None:
        run("curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal", env=env)
    run("rustc --version && cargo --version", env=env)

    if not BULLET_DIR.exists():
        run(f"git clone --depth 1 https://github.com/jw1912/bullet.git {BULLET_DIR}", env=env)

    print("\n=== 4. BUILD NEKO_TRAINER (CUDA) ===", flush=True)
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
"""
    (TRAINER_DIR / "Cargo.toml").write_text(cargo_toml)
    shutil.copy2(WORK / "train_neko.rs", TRAINER_DIR / "src" / "main.rs")
    if Path("/usr/local/cuda").exists() and "CUDA_PATH" not in env:
        env["CUDA_PATH"] = "/usr/local/cuda"
    t_build0 = time.time()
    run("cargo build --release", env=env, cwd=TRAINER_DIR)
    print(f"[BUILD] cargo build --release finished in {time.time() - t_build0:.1f}s", flush=True)

    print("\n=== 5. DOWNLOAD BINPACK SLICES ===", flush=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    dfrc_slice = DATA_DIR / "dfrc_slice.binpack"
    t80_slice = DATA_DIR / "test80_slice.binpack"
    download_and_align_binpack(HF_DFRC, dfrc_slice, SLICE_BYTES)
    download_and_align_binpack(HF_T80, t80_slice, SLICE_BYTES)

    print("\n=== 6. RUN 2-SUPERBATCH MIXED SMOKE TRAIN ===", flush=True)
    if CKPT_DIR.exists():
        shutil.rmtree(CKPT_DIR)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    train_env = env.copy()
    train_env.update({
        "DATA_SPECS": f"{dfrc_slice}:0.75,{t80_slice}:0.25",
        "NET_ID": "nekochess_smoke",
        "OUT_DIR": str(CKPT_DIR),
        "BATCH_SIZE": "16384",
        "BATCHES_PER_SB": "32",
        "START_SB": "1",
        "END_SB": "2",
        "SAVE_RATE": "2",
        "BUF_MB": "64",
        "THREADS": "4",
        "EVAL_FENS": "1",
        "INIT_LR": "0.001",
        "FINAL_LR": "0.0005",
        "WDL_START": "0.25",
        "WDL_END": "0.25",
    })
    t_tr0 = time.time()
    out = run_capture(f"{TRAINER_DIR}/target/release/neko_trainer", env=train_env)
    tr_sec = time.time() - t_tr0
    total_pos = 16384 * 32 * 2
    print(f"[TRAIN] 2 superbatches ({total_pos:,} positions) in {tr_sec:.2f}s ({total_pos / max(tr_sec, 1e-6):,.0f} pos/s incl. eval/save)", flush=True)

    bullet_evals = {}
    for line in out.splitlines():
        if line.startswith("EVAL_CHECK|"):
            _, fen, cp_str = line.split("|")
            bullet_evals[fen] = float(cp_str)
    if len(bullet_evals) != len(EVAL_FENS):
        raise RuntimeError(f"Expected {len(EVAL_FENS)} EVAL_CHECK lines, got {len(bullet_evals)}")

    print("\n=== 7. EXPORT TO NEKO v1 ===", flush=True)
    qbin = CKPT_DIR / "nekochess_smoke-2" / "quantised.bin"
    neko_path = Path("/content/smoke.neko")
    print(f"quantised.bin size = {qbin.stat().st_size:,} bytes", flush=True)
    run(f"python3 {WORK / 'export_neko.py'} {qbin} {neko_path}")

    print("\n=== 8. COMPILE & SELFTEST LINUX NEKOCHESS ===", flush=True)
    exe = Path("/content/nekochess")
    run(f"g++ -std=c++20 -O3 -march=x86-64 -pthread -DNDEBUG {WORK}/src/*.cpp -o {exe}")
    run(f"{exe} --selftest")

    print("\n=== 9. EVAL EQUIVALENCE CHECK (12 DIVERSE FENS) ===", flush=True)
    uci_lines = ["uci", f"setoption name EvalFile value {neko_path}", "isready"]
    for fen in EVAL_FENS:
        uci_lines.append(f"position fen {fen}")
        uci_lines.append("eval")
    uci_lines.append("quit")
    proc = subprocess.run(
        [str(exe)],
        input="\n".join(uci_lines) + "\n",
        capture_output=True,
        text=True,
        check=True,
    )
    if "Loaded NNUE" not in proc.stdout:
        print(proc.stdout)
        raise RuntimeError("NekoChess failed to load smoke.neko!")

    neko_evals = []
    for line in proc.stdout.splitlines():
        m = re.fullmatch(r"(-?\d+)\s+cp", line.strip())
        if m:
            neko_evals.append(int(m.group(1)))
    if len(neko_evals) != len(EVAL_FENS):
        print(proc.stdout)
        raise RuntimeError(f"Expected {len(EVAL_FENS)} eval lines, got {len(neko_evals)}")

    print(f"\n{'#':>2} {'Pcs':>3} {'Bkt':>3} {'Bullet':>10} {'Neko':>6} {'Diff':>8}  FEN")
    print("-" * 100)
    max_diff = 0.0
    for i, (fen, n_cp) in enumerate(zip(EVAL_FENS, neko_evals), 1):
        b_cp = bullet_evals[fen]
        diff = n_cp - b_cp
        max_diff = max(max_diff, abs(diff))
        pcs = count_pieces(fen)
        bkt = output_bucket(pcs)
        print(f"{i:2d} {pcs:3d} {bkt:3d} {b_cp:10.3f} {n_cp:6d} {diff:+8.3f}  {fen}")

    print("-" * 100)
    print(f"max |bullet_cp - nekochess_cp| = {max_diff:.3f} cp", flush=True)
    if all(v == 0 for v in neko_evals):
        raise RuntimeError("All NekoChess evals are 0 — network appears trivial/empty!")
    if max_diff > 5.0:
        raise RuntimeError(f"EQUIVALENCE FAILED: max_diff={max_diff:.3f} cp > 5.0 cp")
    print("SMOKE TEST PASSED (max_diff <= 5.0 cp)!", flush=True)


if __name__ == "__main__":
    main()
