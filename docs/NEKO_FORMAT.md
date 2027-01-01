# `NEKO` v1 Binary Format Specification

The `NEKO` v1 `.neko` file stores a quantised `(768 × 10 → HIDDEN_SIZE) × 2 → 1 × 8` SCReLU NNUE network in **little-endian** byte order.

**Total exact file sizes (`40`-byte header + raw `int16_t` payload):**
- **`HIDDEN_SIZE = 2048` (current `v3`):** **`31,526,968` bytes** (`40` + `31,526,928`)
- **`HIDDEN_SIZE = 1024` (legacy `v2.3`):** **`15,763,512` bytes** (`40` + `15,763,472`)

---

## 1. Header Layout (`40` bytes, struct `<4sIIIIIiiiI`)

| Offset | Type | Field | Expected Value (v1) |
| ---: | :--- | :--- | :--- |
| `0` | `char[4]` | `magic` | `"NEKO"` (`4E 45 4B 4F`) |
| `4` | `uint32` | `version` | `1` |
| `8` | `uint32` | `input_size` | `768` (`12` piece types × `64` squares) |
| `12` | `uint32` | `king_buckets` | `10` |
| `16` | `uint32` | `hidden_size` | `2048` (current `v3`) or `1024` (legacy `v2.3`) |
| `20` | `uint32` | `output_buckets` | `8` |
| `24` | `int32` | `qa` | `255` |
| `28` | `int32` | `qb` | `64` |
| `32` | `int32` | `eval_scale` | `400` |
| `36` | `uint32` | `reserved` | `0` |

---

## 2. Weight Payload Layout (all `int16_t`)

| Section | Shape | Elements (`2048` / `1024`) | Bytes (`2048` / `1024`) | Notes |
| :--- | :--- | ---: | ---: | :--- |
| `l0w` | `[10][768][H]` | 15,728,640 / 7,864,320 | 31,457,280 / 15,728,640 | Folded `l0w + repeat(l0f, 10)`, quantised by `QA = 255` |
| `l0b` | `[H]` | 2,048 / 1,024 | 4,096 / 2,048 | Quantised by `QA = 255` |
| `l1w` | `[8][2H]` | 32,768 / 16,384 | 65,536 / 32,768 | Transposed from Bullet; STM `[0..H]`, NTM `[H..2H]`; quantised by `QB = 64`; **strictly `[-128, 128]`** |
| `l1b` | `[8]` | 8 / 8 | 16 / 16 | Quantised by `QA * QB = 16320` |

> **Note on Bullet 64-byte padding:** `jw1912/bullet` pads `quantised.bin` to a 64-byte boundary using repeating ASCII bytes `b"bullet"` (48-byte trailer: `31,526,928 → 31,526,976` for `2048`, `15,763,472 → 15,763,520` for `1024`). `scripts/export_neko.py` verifies and strips that exact trailer automatically.

---

## 3. Feature Indexing & King Buckets

Relative to perspective `p ∈ {WHITE, BLACK}`:
- `rel_king = (p == WHITE) ? king_sq : (king_sq ^ 56)` (A1 = 0 .. H8 = 63)
- `mirror = (rel_king & 7) >= 4` (horizontal mirror files `e–h → a–d`)
- `bucket = KING_BUCKET[rel_king]`
- `rel_sq = (p == WHITE) ? piece_sq : (piece_sq ^ 56)`; if `mirror`, `rel_sq ^= 7`
- `rel_color = (piece_color == p) ? 0 : 1`
- `feature_index = bucket * 768 + rel_color * 384 + piece_type * 64 + rel_sq`

where `piece_type ∈ {PAWN=0, KNIGHT=1, BISHOP=2, ROOK=3, QUEEN=4, KING=5}` and:

```text
KING_BUCKET[64] (rank 1 -> rank 8):
  Rank 1: 0, 1, 2, 3,  3, 2, 1, 0
  Rank 2: 4, 4, 5, 5,  5, 5, 4, 4
  Rank 3: 6, 6, 7, 7,  7, 7, 6, 6
  Rank 4: 8, 8, 8, 8,  8, 8, 8, 8
  Rank 5: 8, 8, 8, 8,  8, 8, 8, 8
  Rank 6: 9, 9, 9, 9,  9, 9, 9, 9
  Rank 7: 9, 9, 9, 9,  9, 9, 9, 9
  Rank 8: 9, 9, 9, 9,  9, 9, 9, 9
```

---

## 4. Output Bucket & Overflow-Safe `SCReLU` Forward Pass

```cpp
// HIDDEN_SIZE = 2048 (current v3) or 1024 (legacy v2.3)
int bucket = std::clamp((piece_count - 2) / 4, 0, 7);

int64_t sum = 0;
for (int i = 0; i < HIDDEN_SIZE; ++i) {
    int64_t a = std::clamp<int64_t>(stm_acc[i], 0, QA);
    sum += (a * l1w[bucket][i]) * a;
}
for (int i = 0; i < HIDDEN_SIZE; ++i) {
    int64_t a = std::clamp<int64_t>(ntm_acc[i], 0, QA);
    sum += (a * l1w[bucket][HIDDEN_SIZE + i]) * a;
}

// Equivalent to (((sum / QA) + l1b[bucket]) * EVAL_SCALE) / (QA * QB)
int eval_cp = static_cast<int>(((sum / QA) + l1b[bucket]) * EVAL_SCALE / (QA * QB));
```

In x86-64 AVX2/SSE2 SIMD, compute `prod = _mm256_mullo_epi16(clamped, weight)` (safe because `0 <= clamped <= 255` and `|weight| <= 128`, so `|prod| <= 32,640 < 32,767`), then accumulate `_mm256_madd_epi16(prod, clamped)` into `int32`. At `HIDDEN_SIZE = 2048`, SIMD implementations must widen `int32` accumulator lanes to `int64` before the final horizontal reduction to prevent lane overflow.
