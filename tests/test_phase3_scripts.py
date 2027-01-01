import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]


def load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


colab_train = load_module("colab_train", "scripts/colab_train.py")
local_train = load_module("local_train", "scripts/local_train.py")


class TestPhase3Scripts(unittest.TestCase):
    def test_resolve_selfplay_url_gdrive_id(self):
        with mock.patch.dict(os.environ, {"SELFPLAY_GDRIVE_ID": "abc123_XYZ-9"}, clear=True):
            self.assertEqual(
                colab_train.resolve_selfplay_url(),
                "https://drive.usercontent.google.com/download?id=abc123_XYZ-9&export=download&confirm=t",
            )

    def test_resolve_selfplay_url_prefers_direct_url(self):
        with mock.patch.dict(
            os.environ,
            {
                "SELFPLAY_URL": "https://example.com/sp.data.zst",
                "SELFPLAY_GDRIVE_ID": "ignored_id",
            },
            clear=True,
        ):
            self.assertEqual(colab_train.resolve_selfplay_url(), "https://example.com/sp.data.zst")

    def test_detect_selfplay_format(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(colab_train.detect_selfplay_format("https://x/a.data.zst"), "zst")
            self.assertEqual(colab_train.detect_selfplay_format("https://x/a.data.gz"), "gz")
            self.assertEqual(colab_train.detect_selfplay_format("https://x/a.data"), "raw")
        with mock.patch.dict(os.environ, {"SELFPLAY_GDRIVE_ID": "id1"}, clear=True):
            self.assertEqual(colab_train.detect_selfplay_format("https://drive.usercontent.google.com/download?id=id1"), "zst")
        with mock.patch.dict(os.environ, {"SELFPLAY_FORMAT": "raw"}, clear=True):
            self.assertEqual(colab_train.detect_selfplay_format("https://x/a.data.zst"), "raw")

    def test_sha256_and_magic_and_alignment_checks(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sample.zst"
            payload = b"\x28\xb5\x2f\xfd" + b"\x00" * 60
            p.write_bytes(payload)
            digest = colab_train.sha256_file(p)
            self.assertEqual(len(digest), 64)
            colab_train.verify_magic_and_size(p, "zst", 64)
            with self.assertRaises(RuntimeError):
                colab_train.verify_magic_and_size(p, "gz", 64)
            with self.assertRaises(RuntimeError):
                colab_train.verify_magic_and_size(p, "zst", 100)

            dpath = Path(td) / "ok.data"
            dpath.write_bytes(b"\x01" * 96)
            self.assertEqual(colab_train.verify_selfplay_data(dpath, colab_train.sha256_file(dpath)), 3)
            with self.assertRaises(RuntimeError):
                colab_train.verify_selfplay_data(dpath, "0" * 64)

            bad = Path(td) / "bad.data"
            bad.write_bytes(b"\x01" * 33)
            with self.assertRaises(RuntimeError):
                colab_train.verify_selfplay_data(bad)

    def test_local_train_build_env_flags_phase3(self):
        argv = [
            "local_train.py",
            "--net-id", "nekochess_phase3",
            "--data-mix", "phase3",
            "--start-sb", "1",
            "--end-sb", "120",
            "--final-sb", "120",
            "--init-lr", "0.00015",
            "--final-lr", "0.000005",
            "--wdl-start", "0.35",
            "--wdl-end", "0.45",
            "--selfplay-gdrive-id", "1pa39VSRG-MItXDZxS_Z5F3Kse4L4h1lG",
            "--selfplay-format", "zst",
            "--selfplay-min-bytes", "5900000000",
            "--selfplay-sha256", "f5108894f3a586c96efb2132fdcce3fdf1dc9837190378010052b443f088c65e",
            "--selfplay-raw-sha256", "7838a2756b63cc8ad71a14874343ed5df0817a773bb10352b6c7729692ec01fc",
        ]
        with mock.patch.object(sys, "argv", argv):
            args = local_train.parse_args()
        flags = local_train.build_env_flags(args)
        pairs = [flags[i + 1] for i in range(0, len(flags), 2)]
        self.assertIn("DATA_MIX=phase3", pairs)
        self.assertIn("SELFPLAY_GDRIVE_ID=1pa39VSRG-MItXDZxS_Z5F3Kse4L4h1lG", pairs)
        self.assertIn("SELFPLAY_FORMAT=zst", pairs)
        self.assertIn("SELFPLAY_MIN_BYTES=5900000000", pairs)
        self.assertIn("SELFPLAY_SHA256=f5108894f3a586c96efb2132fdcce3fdf1dc9837190378010052b443f088c65e", pairs)
        self.assertIn("SELFPLAY_RAW_SHA256=7838a2756b63cc8ad71a14874343ed5df0817a773bb10352b6c7729692ec01fc", pairs)
        for kv in pairs:
            self.assertNotIn("&", kv)
            self.assertNotIn(" ", kv)

    def test_phase3_bt6_mix_config(self):
        self.assertEqual(len(colab_train.BT6_DATASETS), 5)
        for name, url, min_bytes in colab_train.BT6_DATASETS:
            self.assertTrue(name.endswith(".binpack"))
            self.assertTrue(url.startswith("https://huggingface.co/datasets/"))
            self.assertGreater(min_bytes, 7_000_000_000)

        datasets, specs, is_phase3, min_disk = colab_train.get_mix_config("phase3_bt6")
        self.assertTrue(is_phase3)
        self.assertEqual(len(datasets), 5)
        self.assertGreaterEqual(min_disk, 58.0)
        weights = [float(item.rsplit(":", 1)[1]) for item in specs.split(",")]
        self.assertAlmostEqual(sum(weights), 1.0, places=6)
        self.assertIn("bt6_2024_01.binpack:0.20", specs)
        self.assertIn("wrongIsRight.binpack:0.15", specs)
        self.assertIn("selfplay.data:0.10", specs)

        argv = [
            "local_train.py",
            "--net-id", "nekochess_phase3_bt6",
            "--data-mix", "phase3_bt6",
        ]
        with mock.patch.object(sys, "argv", argv):
            args = local_train.parse_args()
        self.assertIn("DATA_MIX=phase3_bt6", local_train.build_env_flags(args))

    def test_colab_optimizations_present(self):
        src = (ROOT / "scripts" / "colab_train.py").read_text(encoding="utf-8")
        self.assertIn('"-T0"', src)
        self.assertIn("target-cpu=native", src)
        self.assertIn('lto = "thin"', src)
        self.assertIn('env_opt("BUF_MB", "256")', src)
        self.assertIn('env_opt("BATCH_QUEUE_SIZE", "128")', src)
        self.assertIn("gzip -1", src)
        self.assertIn("export_ex.submit", src)
        self.assertIn("dl_ex.submit", src)
        self.assertIn("[GPU_UTIL]", src)
        self.assertNotIn('tar_env["GZIP"]', src)

    def test_colab_load_env_file(self):
        with tempfile.TemporaryDirectory() as td:
            env_path = Path(td) / "train_env.json"
            env_path.write_text(
                json.dumps({"DATA_MIX": "phase3_bt6", "START_SB": 21, "NET_ID": "test_net"}),
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {"DATA_MIX": "old"}, clear=True):
                count = colab_train.load_env_file(env_path)
                self.assertEqual(count, 3)
                self.assertEqual(os.environ["DATA_MIX"], "phase3_bt6")
                self.assertEqual(os.environ["START_SB"], "21")
                self.assertEqual(os.environ["NET_ID"], "test_net")

    def test_local_train_env_dict_and_flags_parity(self):
        argv = [
            "local_train.py",
            "--net-id", "nekochess_phase3_bt6",
            "--data-mix", "phase3_bt6",
            "--start-sb", "21",
            "--end-sb", "120",
            "--final-sb", "120",
            "--wdl-start", "0.2667",
            "--wdl-end", "0.35",
            "--init-lr", "0.0002",
            "--final-lr", "0.000005",
            "--save-rate", "20",
        ]
        with mock.patch.object(sys, "argv", argv):
            args = local_train.parse_args()
        env_dict = local_train.build_env_dict(args)
        flags = local_train.build_env_flags(args)
        self.assertEqual(len(flags), 2 * len(env_dict))
        for i in range(0, len(flags), 2):
            self.assertEqual(flags[i], "--env")
            k, v = flags[i + 1].split("=", 1)
            self.assertEqual(env_dict[k], v)

    def test_detached_launch_script_compiles(self):
        src = local_train.build_detached_launch_script()
        compile(src, "detached_launch.py", "exec")
        self.assertIn("start_new_session=True", src)
        self.assertIn("LAUNCHED_PID=", src)
        self.assertIn("/content/colab_train.py", src)

    def test_tail_script_normal_slice_and_gen_handoff(self):
        tail_src = local_train.build_tail_script()
        compile(tail_src, "tail_remote.py", "exec")

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            tail_py = d / "tail.py"
            tail_py.write_text(tail_src, encoding="utf-8")
            log_p = d / "runner.log"
            done_p = d / "DONE"
            pid_p = d / "runner.pid"
            gen_p = d / "tail_gen"

            def base_env(offset: int, gen: int, slice_sec: float):
                env = os.environ.copy()
                env.update({
                    "NEKO_LOG_PATH": str(log_p),
                    "NEKO_DONE_PATH": str(done_p),
                    "NEKO_PID_PATH": str(pid_p),
                    "NEKO_GEN_PATH": str(gen_p),
                    "NEKO_TAIL_OFFSET": str(offset),
                    "NEKO_TAIL_GEN": str(gen),
                    "NEKO_TAIL_SLICE_SEC": str(slice_sec),
                    "NEKO_TAIL_PING_SEC": "60",
                })
                return env

            # Test 1: normal streaming + DONE marker + partial line flushed at EOF
            pid_p.write_text(str(os.getpid()), encoding="utf-8")
            log_p.write_bytes(b"line1\nline2\npartial_end")
            done_p.write_text("SUCCESS sb=120 2026-12-31T00:00:00Z\n", encoding="utf-8")
            r1 = subprocess.run([sys.executable, str(tail_py)], env=base_env(0, 1, 10.0), capture_output=True, text=True, timeout=10)
            self.assertEqual(r1.returncode, 0, r1.stderr)
            self.assertIn("line1\nline2\n@@NEKO_OFFSET:12@@\npartial_end\n", r1.stdout)
            self.assertIn("@@NEKO_OFFSET:23@@", r1.stdout)
            self.assertIn("@@NEKO_DONE:SUCCESS sb=120 2026-12-31T00:00:00Z@@", r1.stdout)

            # Test 2: slice rotation keeps exact offset without duplicating or dropping lines
            done_p.unlink()
            log_p.write_bytes(b"alpha\nbeta\npart_")
            r2 = subprocess.run([sys.executable, str(tail_py)], env=base_env(0, 1, 0.6), capture_output=True, text=True, timeout=10)
            self.assertEqual(r2.returncode, 0, r2.stderr)
            self.assertIn("alpha\nbeta\n", r2.stdout)
            self.assertNotIn("part_", r2.stdout)
            expected_off = len(b"alpha\nbeta\n")
            self.assertIn(f"@@NEKO_SLICE_END:{expected_off}@@", r2.stdout)

            log_p.write_bytes(b"alpha\nbeta\npart_complete\ngamma\n")
            done_p.write_text("SUCCESS sb=120\n", encoding="utf-8")
            r3 = subprocess.run([sys.executable, str(tail_py)], env=base_env(expected_off, 2, 10.0), capture_output=True, text=True, timeout=10)
            self.assertEqual(r3.returncode, 0, r3.stderr)
            self.assertNotIn("alpha", r3.stdout)
            self.assertNotIn("beta", r3.stdout)
            self.assertIn("part_complete\ngamma\n", r3.stdout)
            self.assertIn("@@NEKO_DONE:SUCCESS sb=120@@", r3.stdout)

            # Test 3: tail_gen bump terminates active tailer promptly
            done_p.unlink()
            gen_p.write_text("1", encoding="utf-8")
            t0 = time.monotonic()
            proc = subprocess.Popen([sys.executable, str(tail_py)], env=base_env(expected_off, 1, 30.0), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            time.sleep(0.3)
            gen_p.write_text("2", encoding="utf-8")
            proc.communicate(timeout=5)
            elapsed = time.monotonic() - t0
            self.assertEqual(proc.returncode, 0)
            self.assertLess(elapsed, 2.5)

    def test_v3_2048_mix_configs_and_hl_size(self):
        self.assertEqual(local_train.expected_neko_bytes(1024), 15_763_512)
        self.assertEqual(local_train.expected_neko_bytes(2048), 31_526_968)
        self.assertEqual(len(colab_train.V3_DATASETS), 4)
        for name, is_p3_exp, min_disk_exp in [("v3_phase1", False, 65.0), ("v3_phase2", True, 72.0)]:
            datasets, specs, is_p3, min_disk = colab_train.get_mix_config(name)
            self.assertEqual(len(datasets), 4)
            self.assertEqual(is_p3, is_p3_exp)
            self.assertGreaterEqual(min_disk, min_disk_exp)
            weights = [float(item.rsplit(":", 1)[1]) for item in specs.split(",")]
            self.assertAlmostEqual(sum(weights), 1.0, places=6)

        argv = [
            "local_train.py",
            "--net-id", "nekochess_v3_2048_p1",
            "--hl-size", "2048",
            "--data-mix", "v3_phase1",
        ]
        with mock.patch.object(sys, "argv", argv):
            args = local_train.parse_args()
        env_dict = local_train.build_env_dict(args)
        self.assertEqual(env_dict["HL_SIZE"], "2048")
        self.assertEqual(env_dict["DATA_MIX"], "v3_phase1")

    def test_colab_notebook_valid_and_local_cli_defaults(self):
        nb_path = ROOT / "notebooks" / "nekochess_colab_train.ipynb"
        self.assertTrue(nb_path.exists())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
        self.assertEqual(len(code_cells), 3)
        joined = []
        for idx, cell in enumerate(code_cells):
            src = "".join(cell["source"])
            compile(src, f"{nb_path.name}#cell{idx}", "exec")
            joined.append(src)
        all_src = "\n".join(joined)
        for token in ("HL_SIZE = 2048", 'DATA_MIX = "v3_phase1"', "train_bundle.tar.gz", "train_env.json", "runtime.unassign()"):
            self.assertIn(token, all_src)

        with mock.patch.object(sys, "argv", ["local_train.py"]):
            args = local_train.parse_args()
        self.assertEqual(args.gpu, "T4-hm")
        self.assertFalse(args.public_api)

        with mock.patch.object(sys, "argv", ["local_train.py", "--public-api"]):
            args_pub = local_train.parse_args()
        self.assertTrue(args_pub.public_api)
        with mock.patch.object(local_train, "USE_PUBLIC_API", True):
            cmd, _ = local_train.colab_cmd(["sessions"])
            self.assertEqual(cmd, ["colab", "--public-api", "sessions"])

    def test_v3_phase2_xl_mix_and_zst_download(self):
        self.assertEqual(len(colab_train.V3_PHASE2_XL_DATASETS), 7)
        for name, url, min_bytes in colab_train.V3_PHASE2_XL_DATASETS:
            self.assertTrue(name.endswith(".binpack"))
            self.assertTrue(url.startswith("https://huggingface.co/datasets/"))
            self.assertGreater(min_bytes, 7_000_000_000)

        datasets, specs, is_p3, min_disk = colab_train.get_mix_config("v3_phase2_xl")
        self.assertEqual(len(datasets), 7)
        self.assertFalse(is_p3)
        self.assertGreaterEqual(min_disk, 155.0)
        parsed = {}
        for item in specs.split(","):
            p, w = item.rsplit(":", 1)
            parsed[Path(p).name] = float(w)
        self.assertAlmostEqual(sum(parsed.values()), 1.0, places=6)
        self.assertAlmostEqual(
            parsed["test80_2024_03.binpack"]
            + parsed["test80_2024_04.binpack"]
            + parsed["test80_2024_05.binpack"]
            + parsed["test80_2024_06.binpack"],
            0.65,
            places=6,
        )
        self.assertAlmostEqual(parsed["test80.binpack"], 0.10, places=6)
        self.assertAlmostEqual(parsed["nodes5000pv2_UHO.binpack"], 0.15, places=6)
        self.assertAlmostEqual(parsed["dfrc_n5000.binpack"], 0.10, places=6)

        nb = json.loads((ROOT / "notebooks" / "nekochess_colab_train.ipynb").read_text(encoding="utf-8"))
        cell1_src = "".join(nb["cells"][1]["source"])
        self.assertIn('"v3_phase2_xl"', cell1_src)

        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)
            item = (
                "sample.binpack",
                "https://huggingface.co/datasets/linrock/test80-2024/resolve/main/sample.binpack.zst",
                16,
            )
            with mock.patch.object(colab_train, "DATA_DIR", data_dir):
                zstd_calls = []

                def fake_run_ok(cmd, shell=False, capture_output=False, text=False, check=False):
                    if shell:
                        (data_dir / "sample.binpack.zst.part").write_bytes(b"\x28\xb5\x2f\xfd" + b"\x00" * 16)
                        return subprocess.CompletedProcess(cmd, 0, "", "")
                    zstd_calls.append(cmd)
                    self.assertEqual(cmd[:5], ["zstd", "-d", "-T4", "-f", "--rm"])
                    src_p = Path(cmd[5])
                    dst_p = Path(cmd[7])
                    self.assertTrue(src_p.exists())
                    src_p.unlink()
                    dst_p.write_bytes(b"BINP" + b"\x00" * 20)
                    return subprocess.CompletedProcess(cmd, 0)

                with mock.patch.object(colab_train.subprocess, "run", side_effect=fake_run_ok):
                    fname, sz, status = colab_train.download_one(item)
                self.assertEqual((fname, sz, status), ("sample.binpack", 24, "OK"))
                self.assertEqual(len(zstd_calls), 1)
                self.assertTrue((data_dir / "sample.binpack").exists())
                self.assertFalse((data_dir / "sample.binpack.zst").exists())
                self.assertFalse((data_dir / "sample.binpack.part").exists())

                # Re-run skips cleanly
                with mock.patch.object(colab_train.subprocess, "run", side_effect=AssertionError("should skip")):
                    self.assertEqual(colab_train.download_one(item), ("sample.binpack", 24, "SKIP"))

                # Bad zstd magic raises RuntimeError
                (data_dir / "sample.binpack").unlink()

                def fake_bad_zst(cmd, shell=False, capture_output=False, text=False, check=False):
                    (data_dir / "sample.binpack.zst.part").write_bytes(b"BAD!" + b"\x00" * 16)
                    return subprocess.CompletedProcess(cmd, 0, "", "")

                with mock.patch.object(colab_train.subprocess, "run", side_effect=fake_bad_zst):
                    with self.assertRaisesRegex(RuntimeError, "bad zstd magic"):
                        colab_train.download_one(item)

                # Bad BINP magic raises RuntimeError
                (data_dir / "sample.binpack.zst.part").unlink(missing_ok=True)

                def fake_bad_binp(cmd, shell=False, capture_output=False, text=False, check=False):
                    if shell:
                        (data_dir / "sample.binpack.zst.part").write_bytes(b"\x28\xb5\x2f\xfd" + b"\x00" * 16)
                        return subprocess.CompletedProcess(cmd, 0, "", "")
                    Path(cmd[5]).unlink()
                    Path(cmd[7]).write_bytes(b"NOPE" + b"\x00" * 20)
                    return subprocess.CompletedProcess(cmd, 0)

                with mock.patch.object(colab_train.subprocess, "run", side_effect=fake_bad_binp):
                    with self.assertRaisesRegex(RuntimeError, "bad magic"):
                        colab_train.download_one(item)

    def test_v3_phase2_xl_b_mix_and_notebook(self):
        self.assertEqual(len(colab_train.V3_PHASE2_XL_B_DATASETS), 10)
        for idx, (name, url, min_bytes) in enumerate(colab_train.V3_PHASE2_XL_B_DATASETS):
            self.assertTrue(name.endswith(".binpack"))
            self.assertTrue(url.startswith("https://huggingface.co/datasets/"))
            self.assertGreater(min_bytes, 5_000_000_000)
            if idx < 6:
                self.assertTrue(url.endswith(".binpack.zst"), f"Expected early .zst at idx={idx}: {url}")
            else:
                self.assertTrue(url.endswith(".binpack"), f"Expected raw .binpack at idx={idx}: {url}")

        datasets, specs, is_p3, min_disk = colab_train.get_mix_config("v3_phase2_xl_b")
        self.assertEqual(len(datasets), 10)
        self.assertFalse(is_p3)
        self.assertGreaterEqual(min_disk, 170.0)
        parsed = {}
        for item in specs.split(","):
            p, w = item.rsplit(":", 1)
            parsed[Path(p).name] = float(w)
        self.assertEqual(set(parsed.keys()), {name for name, _, _ in datasets})
        self.assertAlmostEqual(sum(parsed.values()), 1.0, places=6)
        self.assertAlmostEqual(parsed["data_pv2_diff100_n5000.binpack"], 0.22, places=6)
        self.assertAlmostEqual(parsed["multinet_pv2_diff100_n5000.binpack"], 0.18, places=6)
        self.assertAlmostEqual(
            parsed["test80_2024_01.binpack"]
            + parsed["test80_2024_02.binpack"]
            + parsed["test80_2023_12.binpack"]
            + parsed["test80_2023_11.binpack"]
            + parsed["test80_2023_10.binpack"]
            + parsed["test80_2023_09.binpack"],
            0.45,
            places=6,
        )
        self.assertAlmostEqual(parsed["wrongIsRight.binpack"], 0.05, places=6)
        self.assertAlmostEqual(parsed["dfrc_n5000.binpack"], 0.10, places=6)

        nb = json.loads((ROOT / "notebooks" / "nekochess_colab_train.ipynb").read_text(encoding="utf-8"))
        cell1_src = "".join(nb["cells"][1]["source"])
        self.assertIn('"v3_phase2_xl_b"', cell1_src)


if __name__ == "__main__":
    unittest.main()
