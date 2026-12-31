#!/usr/bin/env python3
"""Local runner for NekoChess NNUE training on Google Colab (Windows/Linux/macOS).

Keeps the Colab client WebSocket alive in your terminal so Colab's idle reaper
never kills the VM mid-training, automatically syncs checkpoints locally every
SAVE_RATE superbatches, recovers automatically to HTTP polling if a transient
WebSocket disconnect occurs, and ALWAYS stops the Colab VM on exit (success,
error, or Ctrl+C).

Usage:
  python scripts/local_train.py
  python scripts/local_train.py --gpu T4-hm
  python scripts/local_train.py --start-sb 161 --end-sb 320 --final-sb 640 \\
      --wdl-start 0.3125 --wdl-end 0.375 --resume checkpoints/nekochess_phase1_sb160_ckpt.tar.gz
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAIN_RS = ROOT / "trainer" / "train_neko.rs"
EXPORT_PY = ROOT / "scripts" / "export_neko.py"
REMOTE_SCRIPT = ROOT / "scripts" / "colab_train.py"
BUNDLE_PATH = ROOT / "temp" / "train_bundle.tar.gz"
EXPECTED_NEKO_BYTES = 15_763_512


def colab_cmd(args: list[str], extra_env: dict | None = None):
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    return ["colab", *args], env


def run_colab(args: list[str], timeout: float | None = 60, extra_env: dict | None = None, check: bool = False):
    cmd, env = colab_cmd(args, extra_env)
    return subprocess.run(
        cmd,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=check,
    )


def pack_bundle() -> Path:
    for p in (TRAIN_RS, EXPORT_PY, REMOTE_SCRIPT):
        if not p.exists():
            raise FileNotFoundError(f"Missing required file: {p}")
    BUNDLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(BUNDLE_PATH, "w:gz") as tf:
        tf.add(TRAIN_RS, arcname="train_neko.rs")
        tf.add(EXPORT_PY, arcname="export_neko.py")
    print(f"[BUNDLE] Packed {BUNDLE_PATH} ({BUNDLE_PATH.stat().st_size:,} bytes)", flush=True)
    return BUNDLE_PATH


def provision_vm(session: str, gpu_choice: str) -> str:
    if gpu_choice == "auto":
        candidates = [
            ("L4", ["new", "-s", session, "--gpu", "L4"], 35),
            ("A100", ["new", "-s", session, "--gpu", "A100"], 35),
            ("T4-hm", ["new", "-s", session, "--gpu", "T4", "--high-mem"], 45),
        ]
    elif gpu_choice.lower() in ("t4-hm", "t4_hm", "t4hm"):
        candidates = [("T4-hm", ["new", "-s", session, "--gpu", "T4", "--high-mem"], 45)]
    elif gpu_choice.upper() == "L4":
        candidates = [("L4", ["new", "-s", session, "--gpu", "L4"], 45)]
    elif gpu_choice.upper() == "A100":
        candidates = [("A100", ["new", "-s", session, "--gpu", "A100"], 45)]
    else:
        raise ValueError(f"Unsupported --gpu choice: {gpu_choice} (use auto, L4, A100, T4-hm)")

    fast_env = {"COLAB_CLI_ASSIGN_RETRIES": "0"}
    for label, cargs, tmo in candidates:
        print(f"[PROVISION] Trying {label}...", flush=True)
        try:
            r = run_colab(cargs, timeout=tmo, extra_env=fast_env)
            if r.returncode == 0:
                print(f"[PROVISION] {label} session '{session}' is READY.", flush=True)
                return label
            msg = (r.stdout + r.stderr).strip().splitlines()
            tail = msg[-1] if msg else f"rc={r.returncode}"
            print(f"[PROVISION] {label} unavailable ({tail})", flush=True)
        except subprocess.TimeoutExpired:
            print(f"[PROVISION] {label} timed out after {tmo}s; trying next...", flush=True)
        # Ensure we didn't leave a half-created session behind
        try:
            sr = run_colab(["sessions"], timeout=20)
            if f"[{session}]" in sr.stdout:
                print(f"[PROVISION] Detected active '{session}' after timeout/error — proceeding.", flush=True)
                return label
        except Exception:
            pass
    raise RuntimeError("All Colab GPU provisioning attempts failed.")


def check_usage_rate() -> tuple[float | None, float | None]:
    try:
        r = run_colab(["usage"], timeout=20)
        text = r.stdout + r.stderr
        print(text.strip(), flush=True)
        bal = re.search(r"Current balance:\s*([0-9.]+)", text)
        rate = re.search(r"Usage rate:\s*([0-9.]+)/hr", text)
        return (
            float(bal.group(1)) if bal else None,
            float(rate.group(1)) if rate else None,
        )
    except Exception as e:
        print(f"[WARN] colab usage check failed: {e}", flush=True)
        return None, None


def stop_session(session: str):
    print(f"\n[CLEANUP] Stopping Colab session '{session}'...", flush=True)
    for attempt in range(1, 4):
        try:
            r = run_colab(["stop", "-s", session], timeout=40)
            if r.returncode == 0:
                print(f"[CLEANUP] Session '{session}' stopped.", flush=True)
                break
            print(f"[CLEANUP] stop attempt {attempt} rc={r.returncode}: {(r.stderr or r.stdout).strip()[-200:]}", flush=True)
        except Exception as e:
            print(f"[CLEANUP] stop attempt {attempt} error: {e}", flush=True)
        time.sleep(3)
    try:
        sr = run_colab(["sessions"], timeout=20)
        print(sr.stdout.strip(), flush=True)
    except Exception:
        pass
    check_usage_rate()


def prepare_lean_resume_chunks(
    resume_tar: Path, work_dir: Path, chunk_bytes: int = 8 * 1024 * 1024
) -> tuple[list[Path], str, int]:
    """Extract only optimiser_state/{weights,momentum,velocity}.bin, repack lean, and split."""
    if work_dir.exists():
        shutil.rmtree(work_dir)
    extract_dir = work_dir / "extracted"
    extract_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(resume_tar, "r:gz") as tf:
        tf.extractall(extract_dir, filter="data")

    opt_dir = None
    for cand in extract_dir.rglob("optimiser_state"):
        if cand.is_dir():
            opt_dir = cand
            break
    if opt_dir is None:
        raise RuntimeError(f"No optimiser_state/ directory inside {resume_tar}")

    required = ("weights.bin", "momentum.bin", "velocity.bin")
    for name in required:
        p = opt_dir / name
        if not p.exists() or p.stat().st_size <= 1_000_000:
            sz = p.stat().st_size if p.exists() else 0
            raise RuntimeError(f"Invalid resume file {p} (size={sz:,} bytes; expected > 1,000,000)")

    lean_tar = work_dir / "resume_lean.tar.gz"
    with tarfile.open(lean_tar, "w:gz") as tf:
        for name in required:
            tf.add(opt_dir / name, arcname=f"optimiser_state/{name}")

    total_size = lean_tar.stat().st_size
    sha = hashlib.sha256()
    parts: list[Path] = []
    with lean_tar.open("rb") as f:
        idx = 0
        while True:
            chunk = f.read(chunk_bytes)
            if not chunk:
                break
            sha.update(chunk)
            part_path = work_dir / f"resume_part_{idx:03d}"
            part_path.write_bytes(chunk)
            parts.append(part_path)
            idx += 1

    # Free extracted copy immediately
    shutil.rmtree(extract_dir, ignore_errors=True)
    lean_tar.unlink(missing_ok=True)
    return parts, sha.hexdigest(), total_size


def upload_resume_chunked(session: str, resume_tar: Path, work_dir: Path):
    parts, sha256_hex, total_size = prepare_lean_resume_chunks(resume_tar, work_dir)
    print(
        f"[RESUME] Repacked lean optimiser_state ({total_size / 1e6:.1f} MB) -> "
        f"{len(parts)} chunk(s), sha256={sha256_hex[:16]}...",
        flush=True,
    )
    try:
        for p in parts:
            remote = f"/content/{p.name}"
            ok = False
            last_err = ""
            for attempt in range(1, 4):
                try:
                    ru = run_colab(["upload", "-s", session, str(p), remote], timeout=180)
                    if ru.returncode == 0:
                        ok = True
                        print(f"[RESUME] Uploaded {p.name} ({p.stat().st_size / 1e6:.1f} MB)", flush=True)
                        break
                    last_err = (ru.stderr or ru.stdout).strip()[-200:]
                except Exception as e:
                    last_err = str(e)
                print(f"[RESUME WARN] {p.name} attempt {attempt}/3 failed: {last_err}", flush=True)
                time.sleep(2 * attempt)
            if not ok:
                raise RuntimeError(f"Failed to upload resume chunk {p.name}: {last_err}")

        manifest = {
            "parts": [p.name for p in parts],
            "sha256": sha256_hex,
            "size": total_size,
        }
        manifest_path = work_dir / "resume_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        rm = run_colab(["upload", "-s", session, str(manifest_path), "/content/resume_manifest.json"], timeout=60)
        if rm.returncode != 0:
            raise RuntimeError(f"Failed to upload resume_manifest.json: {rm.stderr or rm.stdout}")
        print("[RESUME] Uploaded resume_manifest.json [OK]", flush=True)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def sync_latest_checkpoint(session: str, net_id: str, out_dir: Path, last_synced: list[int]):
    tmp_sb = out_dir / "_latest_sb.txt"
    try:
        r = run_colab(["download", "-s", session, "/content/LATEST_SB", str(tmp_sb)], timeout=45)
        if r.returncode != 0 or not tmp_sb.exists():
            # Expected 404 before first SAVE_RATE checkpoint exists — keep logs quiet
            return
        sb_str = tmp_sb.read_text(encoding="utf-8").strip()
        if not sb_str.isdigit():
            return
        sb = int(sb_str)
        if sb <= last_synced[0]:
            return
        neko_dst = out_dir / f"{net_id}_sb{sb}.neko"
        ckpt_dst = out_dir / f"{net_id}_sb{sb}_ckpt.tar.gz"
        print(f"\n[SYNC] Backing up checkpoint sb={sb} locally...", flush=True)
        r1 = run_colab(["download", "-s", session, "/content/latest.neko", str(neko_dst)], timeout=180)
        r2 = run_colab(["download", "-s", session, "/content/latest_ckpt.tar.gz", str(ckpt_dst)], timeout=300)
        if r1.returncode == 0 and r2.returncode == 0 and neko_dst.exists() and ckpt_dst.exists():
            last_synced[0] = sb
            print(
                f"[SYNC OK] sb={sb}: {neko_dst.name} ({neko_dst.stat().st_size:,}B), "
                f"{ckpt_dst.name} ({ckpt_dst.stat().st_size / 1e6:.1f} MB)",
                flush=True,
            )
        else:
            print(f"[SYNC WARN] sb={sb} download incomplete (rc={r1.returncode},{r2.returncode})", flush=True)
    except Exception as e:
        print(f"[SYNC WARN] {e}", flush=True)
    finally:
        tmp_sb.unlink(missing_ok=True)


def http_poll_until_done(session: str, net_id: str, out_dir: Path, last_synced: list[int]) -> bool:
    print("\n[RECOVERY] WebSocket disconnected — switching to HTTP polling (keeps session alive)...", flush=True)
    tmp_done = out_dir / "_done.txt"
    tmp_log = out_dir / "_train_poll.log"
    last_line = ""
    while True:
        time.sleep(60)
        try:
            sr = run_colab(["sessions"], timeout=25)
            if f"[{session}]" not in sr.stdout:
                print(f"[RECOVERY] Session '{session}' is no longer active on server!", flush=True)
                return False
        except Exception as e:
            print(f"[RECOVERY WARN] sessions check failed: {e}", flush=True)

        # Check DONE file
        try:
            rd = run_colab(["download", "-s", session, "/content/DONE", str(tmp_done)], timeout=30)
            if rd.returncode == 0 and tmp_done.exists():
                status = tmp_done.read_text(encoding="utf-8").strip()
                print(f"[RECOVERY] Remote DONE: {status}", flush=True)
                tmp_done.unlink(missing_ok=True)
                return status.startswith("SUCCESS")
        except Exception:
            pass

        # Tail train.log to show progress and keep proxy warm
        try:
            rl = run_colab(["download", "-s", session, "/content/train.log", str(tmp_log)], timeout=45)
            if rl.returncode == 0 and tmp_log.exists():
                lines = [l.strip() for l in tmp_log.read_text(errors="replace").splitlines() if l.strip()]
                if lines and lines[-1] != last_line:
                    last_line = lines[-1]
                    print(f"[POLL] {last_line}", flush=True)
        except Exception:
            pass
        finally:
            tmp_log.unlink(missing_ok=True)

        sync_latest_checkpoint(session, net_id, out_dir, last_synced)


def download_final_artifacts(session: str, net_id: str, out_dir: Path):
    final_neko = out_dir / f"{net_id}_final.neko"
    final_ckpt = out_dir / f"{net_id}_final_ckpt.tar.gz"
    final_log = out_dir / f"{net_id}_train.log"

    print("\n[DOWNLOAD] Fetching final artifacts...", flush=True)
    r_neko = run_colab(["download", "-s", session, "/content/final.neko", str(final_neko)], timeout=180)
    r_ckpt = run_colab(["download", "-s", session, "/content/final_ckpt.tar.gz", str(final_ckpt)], timeout=300)
    r_log = run_colab(["download", "-s", session, "/content/train.log", str(final_log)], timeout=120)

    ok = True
    if r_neko.returncode == 0 and final_neko.exists():
        sz = final_neko.stat().st_size
        mark = "OK" if sz == EXPECTED_NEKO_BYTES else f"UNEXPECTED SIZE (expected {EXPECTED_NEKO_BYTES:,})"
        print(f"  {final_neko} : {sz:,} bytes [{mark}]", flush=True)
        if sz != EXPECTED_NEKO_BYTES:
            ok = False
    else:
        print(f"  [ERROR] Failed to download final.neko (rc={r_neko.returncode})", flush=True)
        ok = False

    if r_ckpt.returncode == 0 and final_ckpt.exists():
        print(f"  {final_ckpt} : {final_ckpt.stat().st_size / 1e6:.1f} MB [OK]", flush=True)
    else:
        print(f"  [ERROR] Failed to download final_ckpt.tar.gz (rc={r_ckpt.returncode})", flush=True)
        ok = False

    if r_log.returncode == 0 and final_log.exists():
        print(f"  {final_log} : {final_log.stat().st_size:,} bytes [OK]", flush=True)
    return ok


def build_env_flags(args) -> list[str]:
    pairs = [
        ("NET_ID", args.net_id),
        ("DATA_MIX", args.data_mix),
        ("SAVE_RATE", str(args.save_rate)),
    ]
    for flag, key in [
        (args.start_sb, "START_SB"),
        (args.end_sb, "END_SB"),
        (args.final_sb, "FINAL_SB"),
        (args.wdl_start, "WDL_START"),
        (args.wdl_end, "WDL_END"),
        (args.init_lr, "INIT_LR"),
        (args.final_lr, "FINAL_LR"),
        (args.selfplay_gdrive_id, "SELFPLAY_GDRIVE_ID"),
        (args.selfplay_url, "SELFPLAY_URL"),
        (args.selfplay_format, "SELFPLAY_FORMAT"),
        (args.selfplay_min_bytes, "SELFPLAY_MIN_BYTES"),
        (args.selfplay_sha256, "SELFPLAY_SHA256"),
        (args.selfplay_raw_sha256, "SELFPLAY_RAW_SHA256"),
    ]:
        if flag is not None:
            pairs.append((key, str(flag)))
    flags = []
    for k, v in pairs:
        flags.extend(["--env", f"{k}={v}"])
    return flags


def parse_args():
    ap = argparse.ArgumentParser(description="Run NekoChess NNUE training on Colab via the colab CLI.")
    ap.add_argument("--session", default="phase1")
    ap.add_argument("--gpu", default="auto", help="auto (L4->A100->T4-hm), L4, A100, or T4-hm")
    ap.add_argument("--net-id", default="nekochess_phase1")
    ap.add_argument("--data-mix", default="phase1",
                    help="phase1 (75 DFRC/25 T80), phase2 (20 DFRC/80 T80), phase3_bt6 (60 BT6/15 wrongIsRight/15 T80/10 selfplay), phase3 (55 selfplay/35 T80/10 DFRC), phase3_selfplay_only, experimental phase1_diverse/phase2_diverse, or custom DATA_SPECS")
    ap.add_argument("--selfplay-gdrive-id", default=None, help="Google Drive file ID for self-play .data/.zst/.gz")
    ap.add_argument("--selfplay-url", default=None, help="Direct HTTP(S) URL for self-play .data/.zst/.gz")
    ap.add_argument("--selfplay-format", default=None, choices=["zst", "gz", "raw"], help="Override self-play archive format")
    ap.add_argument("--selfplay-min-bytes", type=int, default=None, help="Minimum expected downloaded self-play bytes")
    ap.add_argument("--selfplay-sha256", default=None, help="Expected SHA-256 of downloaded self-play file")
    ap.add_argument("--selfplay-raw-sha256", default=None, help="Expected SHA-256 of uncompressed selfplay.data")
    ap.add_argument("--start-sb", type=int, default=None)
    ap.add_argument("--end-sb", type=int, default=None)
    ap.add_argument("--final-sb", type=int, default=None)
    ap.add_argument("--wdl-start", type=float, default=None)
    ap.add_argument("--wdl-end", type=float, default=None)
    ap.add_argument("--init-lr", type=float, default=None)
    ap.add_argument("--final-lr", type=float, default=None)
    ap.add_argument("--save-rate", type=int, default=20)
    ap.add_argument("--resume", type=Path, default=None, help="Local checkpoint tarball to upload and resume from")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "checkpoints")
    ap.add_argument("--dry-run", action="store_true", help="Pack bundle, print plan, and exit without touching Colab")
    return ap.parse_args()


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.resume and not args.resume.exists():
        raise FileNotFoundError(f"Resume checkpoint not found: {args.resume}")

    bundle = pack_bundle()
    env_flags = build_env_flags(args)

    print("=== NekoChess Colab Local Runner ===")
    print(f"  Session  : {args.session}")
    print(f"  GPU      : {args.gpu}")
    print(f"  Net ID   : {args.net_id}")
    print(f"  Data mix : {args.data_mix}")
    print(f"  Env args : {' '.join(env_flags)}")
    print(f"  Resume   : {args.resume or 'None (fresh)'}")
    print(f"  Out dir  : {args.out_dir}")
    print(f"  Remote   : {REMOTE_SCRIPT}")
    if args.selfplay_gdrive_id or args.selfplay_url:
        src_desc = f"gdrive:{args.selfplay_gdrive_id}" if args.selfplay_gdrive_id else args.selfplay_url
        print(f"  Selfplay : {src_desc} (fmt={args.selfplay_format or 'auto'}, min={args.selfplay_min_bytes or 'default'})")

    if args.dry_run:
        print("[DRY RUN] Verified cleanly — exiting without touching Colab.")
        return

    provisioned = False
    stop_sync = threading.Event()
    last_synced = [0]
    succeeded = False

    try:
        gpu_label = provision_vm(args.session, args.gpu)
        provisioned = True
        _, rate = check_usage_rate()
        if rate is not None and rate > 10.0:
            raise RuntimeError(f"Usage rate {rate:.2f}/hr exceeds safety cap (10.0/hr); aborting.")

        print(f"\n[UPLOAD] {bundle} -> /content/train_bundle.tar.gz", flush=True)
        ru = run_colab(["upload", "-s", args.session, str(bundle), "/content/train_bundle.tar.gz"], timeout=120)
        if ru.returncode != 0:
            raise RuntimeError(f"Upload failed: {ru.stderr or ru.stdout}")

        if args.resume:
            upload_resume_chunked(args.session, args.resume, args.out_dir / "_resume_upload_tmp")

        def sync_loop():
            # Wait 10 minutes before first sync probe so setup/download/early sb skip noisy 404s
            if stop_sync.wait(600):
                return
            while not stop_sync.is_set():
                try:
                    run_colab(["sessions"], timeout=25)
                except Exception:
                    pass
                sync_latest_checkpoint(args.session, args.net_id, args.out_dir, last_synced)
                if stop_sync.wait(300):
                    break

        sync_thread = threading.Thread(target=sync_loop, daemon=True)
        sync_thread.start()

        exec_args = ["exec", "-s", args.session, "--timeout", "0", *env_flags, "-f", str(REMOTE_SCRIPT)]
        print(f"\n[START] Streaming live training from {gpu_label} (Ctrl+C safely stops VM)...\n", flush=True)
        cmd, env = colab_cmd(exec_args)
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        tail_buf = []
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            tail_buf.append(line)
            if len(tail_buf) > 40:
                tail_buf.pop(0)
        rc = proc.wait()

        if rc == 0:
            succeeded = True
        else:
            joined = "".join(tail_buf)
            if any(k in joined for k in ("WebSocketConnectionClosedException", "Connection was lost", "ConnectionError", "RemoteDisconnected")):
                stop_sync.set()
                succeeded = http_poll_until_done(args.session, args.net_id, args.out_dir, last_synced)
            else:
                print(f"\n[ERROR] Remote training exited with rc={rc}", flush=True)
                succeeded = False

        stop_sync.set()
        if succeeded:
            ok = download_final_artifacts(args.session, args.net_id, args.out_dir)
            if ok:
                print("\n============================================", flush=True)
                print("TRAINING SESSION COMPLETE", flush=True)
                print(f"Artifacts saved in: {args.out_dir}", flush=True)
                print("============================================", flush=True)
            else:
                print("\n[WARN] Training succeeded, but one or more final downloads had an issue. Check above!", flush=True)
        else:
            print("\n[WARN] Training did not finish cleanly; saving train.log if reachable...", flush=True)
            run_colab(["download", "-s", args.session, "/content/train.log", str(args.out_dir / f"{args.net_id}_failed_train.log")], timeout=60)
    except KeyboardInterrupt:
        print("\n[INTERRUPTED] Ctrl+C received — stopping VM cleanly...", flush=True)
    finally:
        stop_sync.set()
        if provisioned:
            stop_session(args.session)
        if not succeeded:
            sys.exit(1)


if __name__ == "__main__":
    main()
