#!/usr/bin/env python3
"""Local runner for NekoChess NNUE training on Google Colab (Windows/Linux/macOS).

Launches colab_train.py detached in the background on the VM so the Jupyter
kernel stays idle, then streams /content/runner.log through a rotating,
auto-reconnecting WebSocket log tailer (5-minute clean slices + HTTP tail_gen
handoff). A transient WebSocket drop never leaves the VM orphaned to Colab's
disconnect reaper. Automatically syncs checkpoints locally every SAVE_RATE
superbatches, and ALWAYS stops the Colab VM on exit (success, error, or Ctrl+C).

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
USE_PUBLIC_API = False


def expected_neko_bytes(hl_size: int = 1024) -> int:
    return 40 + ((10 * 768 * hl_size) + hl_size + (8 * 2 * hl_size) + 8) * 2


def colab_cmd(args: list[str], extra_env: dict | None = None):
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    prefix = ["colab", "--public-api"] if USE_PUBLIC_API else ["colab"]
    return [*prefix, *args], env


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
        print(
            "[PROVISION NOTE] google-colab-cli #282/#292 often hits HTTP 503 timeouts on L4/A100 via /tun/m/assign. "
            "For L4/A100, prefer the Web UI notebook: notebooks/nekochess_colab_train.ipynb (or try --public-api).",
            flush=True,
        )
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


def build_detached_launch_script() -> str:
    """Return a remote Python script that spawns colab_train.py detached and exits immediately."""
    return """import os
import subprocess
import sys
from pathlib import Path

for p in ("/content/DONE", "/content/LATEST_SB", "/content/runner.log", "/content/runner.pid", "/content/tail_gen"):
    Path(p).unlink(missing_ok=True)

log_f = open("/content/runner.log", "wb")
proc = subprocess.Popen(
    [sys.executable, "-u", "/content/colab_train.py"],
    stdin=subprocess.DEVNULL,
    stdout=log_f,
    stderr=subprocess.STDOUT,
    start_new_session=True,
    close_fds=True,
)
Path("/content/runner.pid").write_text(str(proc.pid), encoding="utf-8")
log_f.close()
print(f"LAUNCHED_PID={proc.pid}", flush=True)
"""


def build_tail_script() -> str:
    """Return a self-contained remote Python script that tails runner.log with byte-offset resume."""
    return """import os
import sys
import time
from pathlib import Path

log_path = Path(os.environ.get("NEKO_LOG_PATH", "/content/runner.log"))
done_path = Path(os.environ.get("NEKO_DONE_PATH", "/content/DONE"))
pid_path = Path(os.environ.get("NEKO_PID_PATH", "/content/runner.pid"))
gen_path = Path(os.environ.get("NEKO_GEN_PATH", "/content/tail_gen"))

offset = int(os.environ.get("NEKO_TAIL_OFFSET", "0"))
my_gen = int(os.environ.get("NEKO_TAIL_GEN", "1"))
slice_sec = float(os.environ.get("NEKO_TAIL_SLICE_SEC", "300"))
ping_interval = float(os.environ.get("NEKO_TAIL_PING_SEC", "25"))


def pid_alive() -> bool:
    if not pid_path.exists():
        return True
    try:
        pid = int(pid_path.read_text(encoding="utf-8").strip())
    except Exception:
        return True
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        code = ctypes.c_ulong()
        ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(handle)
        return bool(ok) and code.value == STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    stat_file = Path(f"/proc/{pid}/stat")
    if stat_file.exists():
        try:
            content = stat_file.read_text(encoding="utf-8", errors="ignore")
            rp = content.rfind(")")
            if rp != -1 and content[rp + 2 : rp + 3] == "Z":
                return False
        except Exception:
            pass
    return True


def superseded() -> bool:
    if not gen_path.exists():
        return False
    try:
        return int(gen_path.read_text(encoding="utf-8").strip()) > my_gen
    except Exception:
        return False


def drain_lines(fp, include_partial: bool = False):
    chunks = []
    pos = fp.tell()
    while True:
        raw = fp.readline()
        if not raw:
            break
        if not raw.endswith(b"\\n") and not include_partial:
            fp.seek(pos)
            break
        pos = fp.tell()
        chunks.append(raw.decode("utf-8", errors="replace"))
    return chunks, pos


def emit_chunks(chunks, pos):
    if chunks:
        out = "".join(chunks)
        if not out.endswith("\\n"):
            out += "\\n"
        sys.stdout.write(out)
        sys.stdout.write(f"@@NEKO_OFFSET:{pos}@@\\n")
        sys.stdout.flush()
        return True
    return False


wait_deadline = time.monotonic() + 20.0
while not log_path.exists() and time.monotonic() < wait_deadline:
    if superseded():
        raise SystemExit(0)
    if done_path.exists():
        break
    time.sleep(0.25)

if not log_path.exists():
    if done_path.exists():
        status = done_path.read_text(encoding="utf-8", errors="replace").splitlines()[0].strip()
        print(f"@@NEKO_DONE:{status}@@", flush=True)
        raise SystemExit(0)
    print("@@NEKO_DONE:FAILED runner_log_missing@@", flush=True)
    raise SystemExit(1)

t_start = time.monotonic()
last_emit = time.monotonic()
pos = offset

with log_path.open("rb") as fp:
    fp.seek(offset)
    while True:
        if superseded():
            raise SystemExit(0)

        chunks, pos = drain_lines(fp, include_partial=False)
        if emit_chunks(chunks, pos):
            last_emit = time.monotonic()

        if done_path.exists():
            chunks, pos = drain_lines(fp, include_partial=True)
            emit_chunks(chunks, pos)
            raw_done = done_path.read_text(encoding="utf-8", errors="replace").strip()
            status = raw_done.splitlines()[0].strip() if raw_done else "FAILED empty_done"
            print(f"@@NEKO_DONE:{status}@@", flush=True)
            raise SystemExit(0)

        if not pid_alive():
            time.sleep(2.0)
            chunks, pos = drain_lines(fp, include_partial=True)
            emit_chunks(chunks, pos)
            if done_path.exists():
                raw_done = done_path.read_text(encoding="utf-8", errors="replace").strip()
                status = raw_done.splitlines()[0].strip() if raw_done else "FAILED empty_done"
                print(f"@@NEKO_DONE:{status}@@", flush=True)
                raise SystemExit(0)
            print("@@NEKO_DONE:FAILED process_exited_without_done@@", flush=True)
            raise SystemExit(1)

        now = time.monotonic()
        if (now - t_start) >= slice_sec:
            print(f"@@NEKO_SLICE_END:{pos}@@", flush=True)
            raise SystemExit(0)

        if (now - last_emit) >= ping_interval:
            print("@@NEKO_PING@@", flush=True)
            last_emit = now

        time.sleep(0.5)
"""


def bump_remote_tail_gen(session: str, gen: int, tmp_dir: Path):
    gen_file = tmp_dir / "_tail_gen.txt"
    try:
        gen_file.write_text(str(gen), encoding="utf-8")
        run_colab(["upload", "-s", session, str(gen_file), "/content/tail_gen"], timeout=30)
    except Exception as e:
        print(f"[RECONNECT WARN] tail_gen upload failed: {e}", flush=True)
    finally:
        gen_file.unlink(missing_ok=True)


def stream_detached_training(
    session: str,
    net_id: str,
    out_dir: Path,
    last_synced: list[int],
    slice_sec: int = 300,
    max_consec_drops: int = 20,
) -> bool:
    tail_script = out_dir / "_colab_tail.py"
    tail_script.write_text(build_tail_script(), encoding="utf-8")
    offset = 0
    tail_gen = 0
    consec_drops = 0
    try:
        while True:
            tail_gen += 1
            if tail_gen > 1:
                bump_remote_tail_gen(session, tail_gen, out_dir)
                time.sleep(1.0)

            exec_args = [
                "exec",
                "-s",
                session,
                "--timeout",
                "0",
                "--env",
                f"NEKO_TAIL_OFFSET={offset}",
                "--env",
                f"NEKO_TAIL_GEN={tail_gen}",
                "--env",
                f"NEKO_TAIL_SLICE_SEC={slice_sec}",
                "-f",
                str(tail_script),
            ]
            cmd, env = colab_cmd(exec_args)
            t_conn = time.monotonic()
            slice_ended = False
            done_status = None
            tail_buf: list[str] = []

            proc = subprocess.Popen(
                cmd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                stripped = line.strip()
                if stripped.startswith("@@NEKO_OFFSET:") and stripped.endswith("@@"):
                    val = stripped[len("@@NEKO_OFFSET:") : -2]
                    if val.isdigit():
                        offset = int(val)
                    continue
                if stripped == "@@NEKO_PING@@":
                    continue
                if stripped.startswith("@@NEKO_SLICE_END:") and stripped.endswith("@@"):
                    val = stripped[len("@@NEKO_SLICE_END:") : -2]
                    if val.isdigit():
                        offset = int(val)
                    slice_ended = True
                    continue
                if stripped.startswith("@@NEKO_DONE:") and stripped.endswith("@@"):
                    done_status = stripped[len("@@NEKO_DONE:") : -2]
                    continue

                print(line, end="", flush=True)
                tail_buf.append(line)
                if len(tail_buf) > 40:
                    tail_buf.pop(0)

            proc.wait()
            elapsed = time.monotonic() - t_conn

            if done_status is not None:
                if not done_status.startswith("SUCCESS"):
                    print(f"\n[ERROR] Remote training finished with status: {done_status}", flush=True)
                return done_status.startswith("SUCCESS")

            if slice_ended:
                consec_drops = 0
                continue

            # Unexpected WebSocket disconnect or transient exec failure
            if elapsed >= 30.0:
                consec_drops = 0
            consec_drops += 1

            try:
                sr = run_colab(["sessions"], timeout=25)
                if f"[{session}]" not in sr.stdout:
                    print(f"\n[RECONNECT] Session '{session}' is no longer active on server!", flush=True)
                    return False
            except Exception as e:
                print(f"[RECONNECT WARN] sessions check failed: {e}", flush=True)

            if consec_drops > max_consec_drops:
                print(
                    f"\n[ERROR] Exceeded {max_consec_drops} consecutive WebSocket reconnect attempts.",
                    flush=True,
                )
                return False

            backoff = min(15, 3 * consec_drops)
            print(
                f"\n[RECONNECT] WebSocket dropped at byte {offset} — "
                f"reconnecting fresh WebSocket in {backoff}s (attempt {consec_drops}/{max_consec_drops})...",
                flush=True,
            )
            time.sleep(backoff)
    finally:
        tail_script.unlink(missing_ok=True)


def download_final_artifacts(session: str, net_id: str, out_dir: Path, hl_size: int = 1024):
    final_neko = out_dir / f"{net_id}_final.neko"
    final_ckpt = out_dir / f"{net_id}_final_ckpt.tar.gz"
    final_log = out_dir / f"{net_id}_train.log"
    exp_bytes = expected_neko_bytes(hl_size)

    print("\n[DOWNLOAD] Fetching final artifacts...", flush=True)
    r_neko = run_colab(["download", "-s", session, "/content/final.neko", str(final_neko)], timeout=180)
    r_ckpt = run_colab(["download", "-s", session, "/content/final_ckpt.tar.gz", str(final_ckpt)], timeout=300)
    r_log = run_colab(["download", "-s", session, "/content/train.log", str(final_log)], timeout=120)

    ok = True
    if r_neko.returncode == 0 and final_neko.exists():
        sz = final_neko.stat().st_size
        mark = "OK" if sz == exp_bytes else f"UNEXPECTED SIZE (expected {exp_bytes:,})"
        print(f"  {final_neko} : {sz:,} bytes [{mark}]", flush=True)
        if sz != exp_bytes:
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


def build_env_dict(args) -> dict[str, str]:
    env_map: dict[str, str] = {
        "NET_ID": str(args.net_id),
        "DATA_MIX": str(args.data_mix),
        "SAVE_RATE": str(args.save_rate),
        "HL_SIZE": str(args.hl_size),
    }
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
            env_map[key] = str(flag)
    return env_map


def build_env_flags(args) -> list[str]:
    flags = []
    for k, v in build_env_dict(args).items():
        flags.extend(["--env", f"{k}={v}"])
    return flags


def parse_args():
    ap = argparse.ArgumentParser(description="Run NekoChess NNUE training on Colab via the colab CLI.")
    ap.add_argument("--session", default="phase1")
    ap.add_argument("--gpu", default="T4-hm", help="T4-hm (default; reliable via CLI), L4, A100, or auto (L4->A100->T4-hm; prefer Web UI notebook for L4/A100)")
    ap.add_argument("--public-api", action="store_true", help="Pass --public-api to colab CLI to use colaboratory.googleapis.com instead of legacy /tun/m/assign")
    ap.add_argument("--net-id", default="nekochess_phase1")
    ap.add_argument("--hl-size", type=int, default=1024, help="NNUE hidden layer size per perspective (1024 or 2048)")
    ap.add_argument("--data-mix", default="phase1",
                    help="v3_phase1 (50 DFRC/20 T80/20 wrongIsRight/10 BT6), v3_phase2 (45 T80/25 wrongIsRight/15 DFRC/10 BT6/5 selfplay), v3_phase2_xl, v3_phase2_xl_b (153GB Tier-S ODbL), phase1 (75 DFRC/25 T80), phase2 (20 DFRC/80 T80), phase3_bt6, phase3, phase3_selfplay_only, experimental phase1_diverse/phase2_diverse, or custom DATA_SPECS")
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
    global USE_PUBLIC_API
    args = parse_args()
    USE_PUBLIC_API = bool(args.public_api)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.resume and not args.resume.exists():
        raise FileNotFoundError(f"Resume checkpoint not found: {args.resume}")

    bundle = pack_bundle()
    env_flags = build_env_flags(args)

    print("=== NekoChess Colab Local Runner ===")
    print(f"  Session  : {args.session}")
    print(f"  GPU      : {args.gpu}")
    print(f"  Net ID   : {args.net_id}")
    print(f"  HL size  : {args.hl_size}")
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

        print(f"[UPLOAD] {REMOTE_SCRIPT} -> /content/colab_train.py", flush=True)
        rr = run_colab(["upload", "-s", args.session, str(REMOTE_SCRIPT), "/content/colab_train.py"], timeout=60)
        if rr.returncode != 0:
            raise RuntimeError(f"Upload colab_train.py failed: {rr.stderr or rr.stdout}")

        env_json = args.out_dir / "_train_env.json"
        launch_script = args.out_dir / "_colab_launch.py"
        try:
            env_json.write_text(json.dumps(build_env_dict(args), indent=2), encoding="utf-8")
            re_up = run_colab(["upload", "-s", args.session, str(env_json), "/content/train_env.json"], timeout=60)
            if re_up.returncode != 0:
                raise RuntimeError(f"Upload train_env.json failed: {re_up.stderr or re_up.stdout}")

            if args.resume:
                upload_resume_chunked(args.session, args.resume, args.out_dir / "_resume_upload_tmp")

            launch_script.write_text(build_detached_launch_script(), encoding="utf-8")
            rl = run_colab(["exec", "-s", args.session, "--timeout", "60", "-f", str(launch_script)], timeout=90)
            launch_out = (rl.stdout or "") + (rl.stderr or "")
            if rl.returncode != 0 or "LAUNCHED_PID=" not in launch_out:
                raise RuntimeError(f"Detached launch failed (rc={rl.returncode}): {launch_out.strip()[-400:]}")
            pid_line = next((l.strip() for l in launch_out.splitlines() if "LAUNCHED_PID=" in l), "LAUNCHED_PID=?")
            print(f"[LAUNCH] Detached colab_train.py ({pid_line}) — Jupyter kernel is idle & reconnectable.", flush=True)
        finally:
            env_json.unlink(missing_ok=True)
            launch_script.unlink(missing_ok=True)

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

        print(f"\n[START] Streaming live training from {gpu_label} via auto-reconnecting WebSocket (Ctrl+C safely stops VM)...\n", flush=True)
        succeeded = stream_detached_training(args.session, args.net_id, args.out_dir, last_synced)

        stop_sync.set()
        if succeeded:
            ok = download_final_artifacts(args.session, args.net_id, args.out_dir, hl_size=args.hl_size)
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
