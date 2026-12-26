#!/usr/bin/env python3
"""Convert a bullet `quantised.bin` checkpoint into versioned NEKO v1 `.neko` format."""
import argparse
import struct
from pathlib import Path

INPUT_SIZE = 768
KING_BUCKETS = 10
HIDDEN_SIZE = 1024
OUTPUT_BUCKETS = 8
QA = 255
QB = 64
EVAL_SCALE = 400
FORMAT_VERSION = 1

L0W_COUNT = KING_BUCKETS * INPUT_SIZE * HIDDEN_SIZE
L0B_COUNT = HIDDEN_SIZE
L1W_COUNT = OUTPUT_BUCKETS * 2 * HIDDEN_SIZE
L1B_COUNT = OUTPUT_BUCKETS
EXPECTED_RAW_BYTES = (L0W_COUNT + L0B_COUNT + L1W_COUNT + L1B_COUNT) * 2
PADDED_RAW_BYTES = ((EXPECTED_RAW_BYTES + 63) // 64) * 64
PAD_LEN = PADDED_RAW_BYTES - EXPECTED_RAW_BYTES
EXPECTED_PAD_BYTES = (b"bullet" * ((PAD_LEN + 5) // 6))[:PAD_LEN]


def convert(in_path: Path, out_path: Path) -> None:
    raw = in_path.read_bytes()
    if len(raw) == PADDED_RAW_BYTES and PAD_LEN > 0:
        trailer = raw[EXPECTED_RAW_BYTES:]
        if trailer != EXPECTED_PAD_BYTES:
            raise ValueError(
                f"Unexpected {PAD_LEN}-byte trailing padding in {in_path}: "
                f"got {trailer!r}, expected {EXPECTED_PAD_BYTES!r}"
            )
        raw = raw[:EXPECTED_RAW_BYTES]
    elif len(raw) != EXPECTED_RAW_BYTES:
        raise ValueError(
            f"Unexpected quantised.bin size: got {len(raw)} bytes, "
            f"expected {EXPECTED_RAW_BYTES} (or padded {PADDED_RAW_BYTES}) bytes"
        )

    l0w_end = L0W_COUNT * 2
    l0b_end = l0w_end + L0B_COUNT * 2
    l1w_end = l0b_end + L1W_COUNT * 2
    l1w_bytes = raw[l0b_end:l1w_end]
    l1w = struct.unpack(f"<{L1W_COUNT}h", l1w_bytes)
    min_w, max_w = min(l1w), max(l1w)
    if min_w < -128 or max_w > 128:
        raise ValueError(
            f"Output weights exceed SCReLU safe int16 range [-128, 128]: "
            f"min={min_w}, max={max_w}"
        )

    l1b = struct.unpack(f"<{L1B_COUNT}h", raw[l1w_end:])
    hdr = struct.pack(
        "<4sIIIIIiiiI",
        b"NEKO",
        FORMAT_VERSION,
        INPUT_SIZE,
        KING_BUCKETS,
        HIDDEN_SIZE,
        OUTPUT_BUCKETS,
        QA,
        QB,
        EVAL_SCALE,
        0,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(hdr + raw)
    print(
        f"Exported {out_path} ({len(hdr) + len(raw):,} bytes) | "
        f"l1w range=[{min_w}, {max_w}] | l1b={list(l1b)}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path, help="Path to bullet quantised.bin")
    ap.add_argument("output", type=Path, help="Output path for .neko file")
    args = ap.parse_args()
    convert(args.input, args.output)


if __name__ == "__main__":
    main()
