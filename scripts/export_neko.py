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


def layout_for_hidden_size(hidden_size: int) -> dict:
    if hidden_size <= 0 or hidden_size % 64 != 0:
        raise ValueError(f"hidden_size must be a positive multiple of 64, got {hidden_size}")
    l0w_count = KING_BUCKETS * INPUT_SIZE * hidden_size
    l0b_count = hidden_size
    l1w_count = OUTPUT_BUCKETS * 2 * hidden_size
    l1b_count = OUTPUT_BUCKETS
    expected_raw_bytes = (l0w_count + l0b_count + l1w_count + l1b_count) * 2
    padded_raw_bytes = ((expected_raw_bytes + 63) // 64) * 64
    pad_len = padded_raw_bytes - expected_raw_bytes
    expected_pad_bytes = (b"bullet" * ((pad_len + 5) // 6))[:pad_len]
    return {
        "hidden_size": hidden_size,
        "l0w_count": l0w_count,
        "l0b_count": l0b_count,
        "l1w_count": l1w_count,
        "l1b_count": l1b_count,
        "expected_raw_bytes": expected_raw_bytes,
        "padded_raw_bytes": padded_raw_bytes,
        "pad_len": pad_len,
        "expected_pad_bytes": expected_pad_bytes,
        "expected_neko_bytes": 40 + expected_raw_bytes,
    }


def expected_neko_bytes(hidden_size: int = HIDDEN_SIZE) -> int:
    return layout_for_hidden_size(hidden_size)["expected_neko_bytes"]


def convert(in_path: Path, out_path: Path, hidden_size: int = HIDDEN_SIZE) -> None:
    lay = layout_for_hidden_size(hidden_size)
    raw = in_path.read_bytes()
    if len(raw) == lay["padded_raw_bytes"] and lay["pad_len"] > 0:
        trailer = raw[lay["expected_raw_bytes"]:]
        if trailer != lay["expected_pad_bytes"]:
            raise ValueError(
                f"Unexpected {lay['pad_len']}-byte trailing padding in {in_path}: "
                f"got {trailer!r}, expected {lay['expected_pad_bytes']!r}"
            )
        raw = raw[:lay["expected_raw_bytes"]]
    elif len(raw) != lay["expected_raw_bytes"]:
        raise ValueError(
            f"Unexpected quantised.bin size for hidden_size={hidden_size}: got {len(raw)} bytes, "
            f"expected {lay['expected_raw_bytes']} (or padded {lay['padded_raw_bytes']}) bytes"
        )

    l0w_end = lay["l0w_count"] * 2
    l0b_end = l0w_end + lay["l0b_count"] * 2
    l1w_end = l0b_end + lay["l1w_count"] * 2
    l1w_bytes = raw[l0b_end:l1w_end]
    l1w = struct.unpack(f"<{lay['l1w_count']}h", l1w_bytes)
    min_w, max_w = min(l1w), max(l1w)
    if min_w < -128 or max_w > 128:
        raise ValueError(
            f"Output weights exceed SCReLU safe int16 range [-128, 128]: "
            f"min={min_w}, max={max_w}"
        )

    l1b = struct.unpack(f"<{lay['l1b_count']}h", raw[l1w_end:])
    hdr = struct.pack(
        "<4sIIIIIiiiI",
        b"NEKO",
        FORMAT_VERSION,
        INPUT_SIZE,
        KING_BUCKETS,
        hidden_size,
        OUTPUT_BUCKETS,
        QA,
        QB,
        EVAL_SCALE,
        0,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(hdr + raw)
    print(
        f"Exported {out_path} ({len(hdr) + len(raw):,} bytes, hidden={hidden_size}) | "
        f"l1w range=[{min_w}, {max_w}] | l1b={list(l1b)}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path, help="Path to bullet quantised.bin")
    ap.add_argument("output", type=Path, help="Output path for .neko file")
    ap.add_argument("--hidden-size", type=int, default=HIDDEN_SIZE, help="Hidden layer size per perspective")
    args = ap.parse_args()
    convert(args.input, args.output, hidden_size=args.hidden_size)


if __name__ == "__main__":
    main()
