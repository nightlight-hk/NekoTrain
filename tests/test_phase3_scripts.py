import importlib.util
import os
import sys
import tempfile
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


if __name__ == "__main__":
    unittest.main()
