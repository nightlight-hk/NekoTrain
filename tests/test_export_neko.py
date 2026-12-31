#!/usr/bin/env python3
"""Unit tests for NEKO v1 exporter and local runner dry-run bundling."""
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import export_neko  # noqa: E402


class TestExportNeko(unittest.TestCase):
    def _make_raw(self, l1w_val: int = 12, l1b_val: int = 100) -> bytes:
        l0w = b"\x01\x00" * export_neko.L0W_COUNT
        l0b = b"\x02\x00" * export_neko.L0B_COUNT
        l1w = struct.pack(f"<{export_neko.L1W_COUNT}h", *([l1w_val] * export_neko.L1W_COUNT))
        l1b = struct.pack(f"<{export_neko.L1B_COUNT}h", *([l1b_val] * export_neko.L1B_COUNT))
        raw = l0w + l0b + l1w + l1b
        self.assertEqual(len(raw), export_neko.EXPECTED_RAW_BYTES)
        return raw

    def test_exact_size_roundtrip_and_header(self):
        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "quantised.bin"
            out = Path(td) / "model.neko"
            raw = self._make_raw(l1w_val=64, l1b_val=-32)
            inp.write_bytes(raw)
            export_neko.convert(inp, out)

            blob = out.read_bytes()
            self.assertEqual(len(blob), export_neko.EXPECTED_RAW_BYTES + 40)
            hdr = struct.unpack("<4sIIIIIiiiI", blob[:40])
            self.assertEqual(hdr, (b"NEKO", 1, 768, 10, 1024, 8, 255, 64, 400, 0))
            self.assertEqual(blob[40:], raw)

    def test_strips_bullet_64byte_trailer(self):
        with tempfile.TemporaryDirectory() as td:
            raw = self._make_raw(l1w_val=-127, l1b_val=1900)
            padded_inp = Path(td) / "padded.bin"
            exact_inp = Path(td) / "exact.bin"
            out_padded = Path(td) / "padded.neko"
            out_exact = Path(td) / "exact.neko"
            padded_inp.write_bytes(raw + export_neko.EXPECTED_PAD_BYTES)
            exact_inp.write_bytes(raw)
            self.assertEqual(padded_inp.stat().st_size, export_neko.PADDED_RAW_BYTES)

            export_neko.convert(padded_inp, out_padded)
            export_neko.convert(exact_inp, out_exact)
            self.assertEqual(out_padded.read_bytes(), out_exact.read_bytes())

    def test_2048_roundtrip_and_padding(self):
        lay = export_neko.layout_for_hidden_size(2048)
        self.assertEqual(lay["expected_neko_bytes"], 31_526_968)
        self.assertEqual(lay["pad_len"], 48)
        with tempfile.TemporaryDirectory() as td:
            l0w = b"\x01\x00" * lay["l0w_count"]
            l0b = b"\x02\x00" * lay["l0b_count"]
            l1w = struct.pack(f"<{lay['l1w_count']}h", *([42] * lay["l1w_count"]))
            l1b = struct.pack(f"<{lay['l1b_count']}h", *([-16] * lay["l1b_count"]))
            raw = l0w + l0b + l1w + l1b
            self.assertEqual(len(raw), lay["expected_raw_bytes"])

            inp = Path(td) / "quantised_2048.bin"
            out = Path(td) / "model_2048.neko"
            inp.write_bytes(raw + lay["expected_pad_bytes"])
            export_neko.convert(inp, out, hidden_size=2048)

            blob = out.read_bytes()
            self.assertEqual(len(blob), 31_526_968)
            hdr = struct.unpack("<4sIIIIIiiiI", blob[:40])
            self.assertEqual(hdr, (b"NEKO", 1, 768, 10, 2048, 8, 255, 64, 400, 0))
            self.assertEqual(blob[40:], raw)

    def test_rejects_screlu_overflow_weights(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "bad.neko"
            for bad_val in (129, -129):
                inp = Path(td) / f"bad_{bad_val}.bin"
                inp.write_bytes(self._make_raw(l1w_val=bad_val))
                with self.assertRaises(ValueError):
                    export_neko.convert(inp, out)
                self.assertFalse(out.exists())

    def test_rejects_bad_trailer_and_bad_size(self):
        with tempfile.TemporaryDirectory() as td:
            raw = self._make_raw()
            out = Path(td) / "bad.neko"

            bad_pad = Path(td) / "bad_pad.bin"
            bad_pad.write_bytes(raw + b"X" * export_neko.PAD_LEN)
            with self.assertRaises(ValueError):
                export_neko.convert(bad_pad, out)

            bad_sz = Path(td) / "bad_sz.bin"
            bad_sz.write_bytes(raw[:-2])
            with self.assertRaises(ValueError):
                export_neko.convert(bad_sz, out)

    def test_local_train_dry_run_bundle(self):
        temp_dir = ROOT / "temp"
        existed = temp_dir.exists()
        bundle = temp_dir / "train_bundle.tar.gz"
        try:
            proc = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "local_train.py"), "--dry-run"],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("DRY RUN", proc.stdout)
            self.assertIn("phase1", proc.stdout)
            self.assertTrue(bundle.exists())
            with tarfile.open(bundle, "r:gz") as tf:
                names = set(tf.getnames())
            self.assertEqual(names, {"train_neko.rs", "export_neko.py"})
        finally:
            bundle.unlink(missing_ok=True)
            if not existed and temp_dir.exists():
                shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
