# NekoChess NNUE Training Methodology

This document records the complete training methodology, data-hygiene rules, quantization design, and empirical findings behind **NekoChess**'s NNUE network (`~3,117 Elo` on 1 CPU thread as of Clean Phase 2).

---

## 1. Architecture & Quantization

- **Topology:** `(768 × 10 → 1024) × 2 → 1 × 8`
  - **Dual perspective:** Side-to-move (STM) accumulator concatenated ahead of non-side-to-move (NTM) accumulator.
  - **Input features:** 768 sparse binary features (`12 piece types × 64 squares`) routed through **10 horizontally mirrored king input buckets** (files `e–h` mirror onto `a–d`).
  - **Factorized L0 training:** `train_neko.rs` trains a shared `768 × 1024` base table (`l0f`) summed with each king bucket's delta (`l0w`) for faster convergence on rare king squares. `l0f` is folded directly into `l0w` during quantised export — **zero runtime inference overhead**.
  - **Hidden activation:** `SCReLU` (`clamp(x, 0, 1)²`).
  - **Output buckets:** 8 material buckets indexed by `clamp((piece_count - 2) / 4, 0, 7)`.
- **Overflow-safe `SCReLU` quantization:**
  - L0 weights/biases (`l0w`, `l0b`): `int16`, scaled by `QA = 255`, clipped to `[-0.99, 0.99]` pre-quantization.
  - L1 weights (`l1w`): `int16`, scaled by `QB = 64`, clipped to `[-1.98, 1.98]` so `|round(w * 64)| <= 127 <= 128`.
  - L1 biases (`l1b`): `int16`, scaled by `QA * QB = 255 * 64 = 16320`.
  - Because `255² = 65,025` exceeds signed `int16` (`32,767`), inference computes `prod = acc * weight` in `int16` (safe when `|weight| <= 128`) and multiplies by `acc` via `vpmaddwd(prod, acc)` directly into `int32`.

---

## 2. Distillation Objective & Quiet Filtering

### Loss Function
Training uses sigmoid MSE over centipawn evaluations and game results (`EVAL_SCALE = 400.0`):

```text
target = wdl * game_result + (1 - wdl) * sigmoid(cp / 400.0)
loss   = (sigmoid(output) - target)^2
```

`bullet`'s `LinearWDL` smoothly anneals `wdl` across superbatches instead of requiring a separate bootstrap stage.

### Stockfish `.binpack` Quiet Filter (`sf_quiet_filter` in `trainer/train_neko.rs`)
Every position streamed from a `.binpack` file passes:
1. `entry.ply >= 16` (skip trivial opening book plies)
2. `!entry.pos.is_checked(entry.pos.side_to_move())` (not in check)
3. `entry.score.unsigned_abs() <= 10_000` (exclude forced mates / extreme outliers)
4. `entry.mv.mtype() == MoveType::Normal` (exclude castling/en-passant/promotions)
5. `entry.pos.piece_at(entry.mv.to()).piece_type() == PieceType::None` (quiet move — no capture)

Each accepted entry is converted into `bulletformat::ChessBoard` (32 bytes, White-POV `score` and `result` swapped when `stm == Black` so `bulletformat`'s internal conventions match bit-for-bit).

---

## 3. Data Strategy & Critical Lessons Learned

### Primary Clean Datasets
- `dfrc_n5000.binpack` (official Stockfish DFRC / Chess960 games, 5,000 nodes/move)
- `test80-2022-08-aug-16tb7p.v6-dd.min.binpack` (Stockfish-rescored LCZero T80 standard games)
- Custom self-play / sparring `.data` shards generated with [`Nekogen`](https://github.com/nightlight-hk/Nekogen) (32-byte `bulletformat` records, bounded-RAM external shuffle via `nekogen merge --shuffle --mem-mb 512`)

### Streaming Mixed Loader (`MixedDataLoader`)
Rather than pre-converting gigabytes of `.binpack` files to `.data`, `train_neko.rs` streams directly from compressed `.binpack` and raw `.data` sources in parallel using `sfbinpack`, mixes records continuously according to `DATA_SPECS` weights (`path:weight,...`), and Fisher-Yates shuffles each `BUF_MB` (default `512–1024 MB`) buffer before feeding the GPU.

### Empirical Finding: Why Raw `test90` Regressed Strength
During Phase 2 experimentation, mixing **45% raw, unfiltered, un-rescored LCZero `test90` RL self-play** (`test90-2025-septonov-69gb6p.binpack`) at `WDL=0.50` caused:
- **`-107.54 ± 58.11 Elo`** regression vs Phase 1 `sb640` (~`-147 Elo` vs `sb480`)
- Severe collapse of endgame output bucket bias: **`l1b[1]` dropped from `1291` to `75`**
- Noisy, inconsistent target scores compared to Stockfish-rescored `test80`

Switching to **Clean Phase 2** (`80%` Stockfish-rescored `test80` + `20%` `dfrc_n5000`, `0%` raw `test90`, `WDL 0.30 → 0.35`, `LR 2e-4 → 5e-6`, 120 superbatches resumed from `sb480`) produced a **`~+170 Elo` swing**:
- **`Phase2_Clean` vs `Phase1_sb480`** (`10+0.1`, 60g, 1T): **`+23.20 ± 64.70 Elo`** (`17W–13L–30D`, LOS `76.21%`)
- **`Phase2_Clean` vs `Stockfish 3100`** (`10+0.1`, 20g, 1T): **`+17.39 ± 32.48 Elo`** (`6W–5L–9D`, LOS `85.41%`) → **~3,117 Elo (1T)**
- **`Phase2_Clean` vs `LCZero CPU`** (`10+0.1`, 6g, 1T): **`5W–0L–1D`** (`91.7%`, `+416.6 Elo`)
- `l1b[1]` recovered cleanly to **`1910`**, running loss `0.015670`

### Empirical Finding: Phase 1 Stopping Point (`sb480` vs `sb640`)
In head-to-head testing (`10+0.1`, 1T), `Phase1_sb480` outperformed `Phase1_sb640` by **`+40.72 ± 58.52 Elo`** (combined `25W–16L–39D`). Keep periodic checkpoints (`SAVE_RATE=20`) and evaluate multiple checkpoints instead of blindly using the last superbatch!

---

## 4. Phased Training Pipeline

1. **Phase 0 (Optional Drive Cache):** `scripts/phase0_download.py` caches official `.binpack` datasets on Google Drive.
2. **Phase 1 (DFRC-First Foundation):**
   - `75%` `dfrc_n5000` + `25%` `test80`
   - `batch_size = 16384`, `batches_per_sb = 6104` (~100M positions/SB)
   - `AdamW`, Cosine LR `1e-3 → 1e-4` over `640` SB, `WDL 0.25 → 0.50`
   - DFRC forces generalizable positional understanding across all piece placements instead of memorizing standard opening structures.
3. **Phase 2 (Standard Opening Specialization):**
   - Resume from best Phase 1 checkpoint (e.g., `sb480`)
   - `80%` `test80` + `20%` `dfrc_n5000` (retains DFRC regularization against catastrophic forgetting)
   - `120` SB, Cosine LR `2e-4 → 5e-6`, `WDL 0.30 → 0.35`
4. **Phase 3 (Self-Play Alignment):**
   - Collect diverse DFRC/standard games with [`Nekogen`](https://github.com/nightlight-hk/Nekogen) (fixed `5,000` nodes/move, quiet filtering, early adjudication)
   - Merge & shuffle shards with bounded RAM (`nekogen merge merged.data shards/*.data --shuffle --mem-mb 512`)
   - Fine-tune from Phase 2 using `70%` Phase 2 mix + `30%` self-play `.data` at low LR (`1e-4 → 1e-6`)

---

## 5. Colab Operations & Safety

- **NVMe staging rule:** Never stream `.binpack` or `.data` directly from mounted Google Drive during GPU training. `scripts/colab_train.py` downloads datasets directly to local NVMe (`/content/data/`) in parallel and verifies the `b"BINP"` magic header and minimum byte size.
- **Chunked resume uploads:** `scripts/local_train.py` extracts only `optimiser_state/{weights,momentum,velocity}.bin`, repacks lean `.tar.gz`, splits into 8 MB chunks, uploads with retry, and verifies SHA-256 on the VM before compiling Rust.
- **Checkpointing & recovery:** Saves `.neko` + `_ckpt.tar.gz` every `SAVE_RATE` superbatches, polls via HTTP if the Colab WebSocket drops, and unconditionally stops the VM in a `finally:` block so no compute units leak.
- **Verification checklist after every export:**
  1. Confirm output size is exactly `15,763,512` bytes and `|l1w| <= 128`.
  2. Run eval parity (`EVAL_CHECK|` from `train_neko.rs` vs engine `eval` across the 12 FENs — expect startpos symmetry and small `f32 → i16` quantization delta).
  3. Test head-to-head with `fastchess` / `cutechess-cli` before replacing the previous best net.
