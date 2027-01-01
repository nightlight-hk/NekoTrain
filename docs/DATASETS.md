# Forensically Audited Training Dataset Catalog

Complete quality-verified catalog of all chess `.binpack` and `.data` datasets evaluated for **NekoChess** (`NekoTrain`). Every audited row below was measured uniformly from real binary slices — **no estimated or extrapolated metrics** are included for unsliced files.

**Audit Date:** 2027-01-02  
**Reference Network:** `nekochess_v3_2048_p2_xl_final.neko` (`(768×10 → 2048)×2 → 1×8`, `31,526,968` bytes)

---

## 1. Forensic Audit Methodology

1. **Slice extraction:** 4 MiB HTTP Range request (`bytes=0-4194303`), decompressed via `zstd` up to 6 MiB for `.binpack.zst`, trimmed cleanly at the last complete `BINP` chunk (`>= 3` chunks per file; `2,172` unmerged chunks for `test90_2025_raw`).
2. **Binary scan (`sfbinpack 0.6.5`):** Filtered with the exact `sf_quiet_filter` used in `trainer/train_neko.rs` (`|cp| <= 10000`, `ply >= 16`, normal non-capture move, not in check).
   - **STM-relative convention:** `sfbinpack 0.6.5` `entry.score` and `entry.result` are side-to-move relative.
   - **Calibration bands:** Expected win-rate in `[-50..50]`, `[100..200]`, and `[300..500]` cp (ideal `EVAL_SCALE=400` sigmoid targets: **`~0.500`**, **`~0.59`**, **`~0.73`–`0.81`**).
   - **`zero_dec%`:** Percentage of decisive (`result != 0`) quiet positions carrying an exact `0 cp` label (flags broken/defaulted/clamped evaluations).
3. **Static-eval cross-check:** Uniform Algorithm-R reservoir sample of `500` quiet FENs per dataset scored by `nekochess_v3_2048_p2_xl_final.neko` (`13,500` FENs total):
   - **`r`:** Pearson correlation (both `label_cp` and `neko_cp` clamped to `[-1000, 1000]`).
   - **`sign%`:** Sign agreement on `|label_cp| >= 100` (`neko_cp != 0`).
   - **`scale`:** `median(|label_cp| / |neko_cp|)` where `|neko_cp| >= 50` and `|label_cp| <= 1500` (detects soft/compressed scales such as 1-node Lc0 relabels).
   - **`MAE<=1k`:** Mean absolute error in centipawns where `|label_cp| <= 1000`.

### Tier Definitions
- **Tier S (Primary Pool):** ODbL, clean Stockfish search labels, `zero_dec% <= 0.25%`, `MSE <= 0.060`, `r >= 0.79`, `sign% >= 93%`, well-calibrated WDL bands, healthy `>=3k%` tail.
- **Tier A (Situational / Older ODbL):** Clean ODbL Stockfish search labels, but noisier older-generation WDL calibration (`MSE ~0.067–0.079`).
- **Tier B (Caution / Cap Weight):** Eval-scale distortion, elevated `zero_dec%`, extreme tail inflation, or truncated scores — avoid high weights.
- **Tier C / Avoid (Rejected or License-Restricted):** Raw un-rescored self-play (proven Elo regression), or non-ODbL/MIT license (`LGPL-3.0`).

---

## 2. Master Audited Dataset Table (`27` Binary-Verified Datasets)

### Tier S — Gold-Standard ODbL Stockfish Search Data

| Dataset | Repo / File | Raw Size | Status | Quiet% | `p50 \|cp\|` | `zero_dec%` | `MSE` | WDL `[100..200]` / `[300..500]` | `r` | `Sign%` | Scale | `MAE<=1k` | `>=3k%` | Notes |
| :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`data_pv2_diff100_n5000`** | `official-stockfish/master-binpacks` / `data_pv-2_diff-100_nodes-5000.binpack` | 31.58 GB | **Untouched** | 74.3% | 278 | **0.091%** | **0.03307** | `0.601 / 0.781` | **+0.954** | **97.9%** | 0.978 | 118.2 | 3.59% | **Best overall new find** — MultiPV=2 sharp/tactical, ultra-clean |
| **`nodes5000pv2_UHO`** | `official-stockfish/master-binpacks` / `nodes5000pv2_UHO.binpack` | 40.29 GB | Used (`p2_xl`) | 73.5% | 277 | **0.084%** | **0.03630** | `0.599 / 0.802` | **+0.939** | **97.5%** | 0.886 | 131.1 | 0.30% | Cleanest UHO distribution, minimal extreme tail |
| **`multinet_pv2_diff100_n5000`** | `official-stockfish/master-binpacks` / `multinet_pv-2_diff-100_nodes-5000.binpack` | 27.64 GB | **Untouched** | 73.6% | 292 | **0.106%** | **0.03805** | `0.617 / 0.818` | **+0.957** | **98.2%** | 0.841 | 132.6 | 1.19% | Top diversity & highest sign agreement among Tier S |
| **`dfrc_n5000`** | `official-stockfish/master-binpacks` / `dfrc_n5000.binpack` | 37.48 GB | Used (`p1/p2/xl`) | 73.3% | 274 | 0.160% | 0.04018 | `0.594 / 0.781` | **+0.966** | 97.1% | 0.966 | 110.9 | 3.57% | Best positional regularizer (Chess960/DFRC) |
| **`wrongIsRight_nodes5000pv2`** | `official-stockfish/master-binpacks` / `wrongIsRight_nodes5000pv2.binpack` | 7.32 GB | Used (`v3_p1`) | 75.7% | 80 | 0.124% | **0.02619** | `0.605 / 0.842` | **+0.950** | 96.0% | 0.764 | 104.1 | 0.21% | Endgame-heavy (`mean_pieces = 11.7`), ultra-clean |
| **`test80_2022_08`** | `official-stockfish/master-binpacks` / `test80-2022-08-aug-16tb7p.v6-dd.min.binpack` | 10.81 GB | Used (`p1/p2/xl`) | 59.0% | 130 | 0.123% | 0.05297 | `0.576 / 0.803` | +0.874 | 95.5% | 0.780 | 109.9 | 1.76% | Proven Standard-chess baseline (`mean_pieces = 16.4`) |
| **`test80_2023_06`** | `linrock/test80-2023` / `test80-2023-06-jun-2tb7p.min-v2.v6.binpack.zst` | 15.03 GB *(zst)* | **Untouched** | 48.8% | 101 | 0.200% | 0.05892 | `0.579 / 0.803` | +0.896 | 95.7% | 0.852 | 100.1 | 1.54% | Clean `min-v2.v6` Stockfish-rescored Lc0 T80 |
| **`test80_2023_07`** | `linrock/test80-2023` / `test80-2023-07-jul-2tb7p.min-v2.v6.binpack.zst` | 13.79 GB *(zst)* | **Untouched** | 48.8% | 96 | 0.179% | 0.05708 | `0.579 / 0.796` | +0.878 | 93.5% | 0.750 | 101.2 | 1.34% | Clean `min-v2.v6` |
| **`test80_2023_09`** | `linrock/test80-2023` / `test80-2023-09-sep-2tb7p.min-v2.v6.binpack.zst` | 7.15 GB *(zst)* | **Untouched** | 49.2% | 86 | 0.208% | 0.05460 | `0.571 / 0.794` | +0.812 | 95.8% | 0.686 | 107.8 | 1.32% | Clean `min-v2.v6` |
| **`test80_2023_10`** | `linrock/test80-2023` / `test80-2023-10-oct-2tb7p.min-v2.v6.binpack.zst` | 6.63 GB *(zst)* | **Untouched** | 49.0% | 84 | 0.197% | 0.05473 | `0.570 / 0.798` | +0.827 | 96.2% | 0.691 | 99.7 | 1.32% | Clean `min-v2.v6` |
| **`test80_2023_11`** | `linrock/test80-2023` / `test80-2023-11-nov-2tb7p.min-v2.v6.binpack.zst` | 5.98 GB *(zst)* | **Untouched** | 48.7% | 84 | 0.202% | 0.05358 | `0.580 / 0.812` | +0.857 | 97.3% | 0.707 | 104.7 | 1.45% | Clean `min-v2.v6` |
| **`test80_2023_12`** | `linrock/test80-2023` / `test80-2023-12-dec-2tb7p.min-v2.v6.binpack.zst` | 6.62 GB *(zst)* | **Untouched** | 49.0% | 82 | 0.220% | 0.05442 | `0.578 / 0.808` | +0.853 | 96.1% | 0.724 | 102.4 | 1.30% | Clean `min-v2.v6` |
| **`test80_2024_01`** | `linrock/test80-2024` / `test80-2024-01-jan-2tb7p.min-v2.v6.binpack.zst` | 7.69 GB *(zst)* | **Untouched** | 49.1% | 79 | 0.219% | 0.05259 | `0.579 / 0.796` | +0.846 | 96.1% | 0.709 | 107.2 | 1.25% | Clean `min-v2.v6` (replaces BT6 relabel!) |
| **`test80_2024_02`** | `linrock/test80-2024` / `test80-2024-02-feb-2tb7p.min-v2.v6.binpack.zst` | 6.91 GB *(zst)* | **Untouched** | 48.9% | 79 | 0.227% | 0.05303 | `0.578 / 0.807` | +0.831 | 96.2% | 0.667 | 96.8 | 1.25% | Clean `min-v2.v6` |
| **`test80_2024_03`** | `linrock/test80-2024` / `test80-2024-03-mar-2tb7p.min-v2.v6.binpack.zst` | 10.48 GB *(raw)* | Used (`p2_xl`) | 49.3% | 77 | 0.216% | 0.05095 | `0.576 / 0.796` | +0.799 | 95.0% | 0.633 | 96.5 | 1.24% | Clean `min-v2.v6` |
| **`test80_2024_04`** | `linrock/test80-2024` / `test80-2024-04-apr-2tb7p.min-v2.v6.binpack.zst` | 14.71 GB *(raw)* | Used (`p2_xl`) | 49.1% | 76 | 0.214% | 0.05164 | `0.578 / 0.805` | +0.806 | 93.4% | 0.761 | 108.5 | 1.32% | Clean `min-v2.v6` |
| **`test80_2024_05`** | `linrock/test80-2024` / `test80-2024-05-may-2tb7p.min-v2.v6.binpack.zst` | 10.57 GB *(raw)* | Used (`p2_xl`) | 49.1% | 78 | 0.204% | 0.05227 | `0.577 / 0.807` | +0.820 | 96.1% | 0.700 | 109.4 | 1.34% | Clean `min-v2.v6` |
| **`test80_2024_06`** | `linrock/test80-2024` / `test80-2024-06-jun-2tb7p.min-v2.v6.binpack.zst` | 9.44 GB *(raw)* | Used (`p2_xl`) | 49.1% | 79 | 0.226% | 0.05312 | `0.579 / 0.802` | +0.828 | 95.1% | 0.734 | 108.1 | 1.33% | Clean `min-v2.v6` |

*(Note: `.zst` sizes above are compressed download sizes; raw decompressed `.binpack` size is roughly `~1.19–1.21×` larger.)*

### Tier A — Situational / Older-Generation ODbL

| Dataset | Repo / File | Raw Size | Status | Quiet% | `p50 \|cp\|` | `zero_dec%` | `MSE` | WDL `[100..200]` / `[300..500]` | `r` | `Sign%` | Scale | `MAE<=1k` | `>=3k%` | Notes |
| :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`farseerT75`** | `official-stockfish/master-binpacks` / `farseerT75.binpack` | 46.98 GB | Untouched | 56.3% | 126 | 0.172% | 0.07859 | `0.582 / 0.796` | +0.908 | 97.5% | 0.854 | 102.4 | 2.43% | Clean labels, but noisier T75-era WDL outcomes (`MSE 0.079`) |
| **`T60T70wIsRightFarseer`** | `official-stockfish/master-binpacks` / `T60T70wIsRightFarseer.binpack` | 32.98 GB | Untouched | 57.6% | 114 | 0.203% | 0.07573 | `0.591 / 0.803` | +0.896 | 97.3% | 0.751 | 107.6 | 2.39% | Older T60/T70 games, noisier WDL outcomes (`MSE 0.076`) |
| **`training_data_pylon`** | `official-stockfish/master-binpacks` / `training_data_pylon.binpack` | 14.37 GB | Untouched | 59.1% | 95 | 0.225% | 0.06683 | `0.584 / 0.801` | +0.852 | 94.8% | 0.727 | 116.1 | 2.06% | Decent diversity, higher `MSE` than `test80` |

### Tier B — Caution / Scale Distortion (Cap Weight or Prefer Tier S)

| Dataset | Repo / File | Raw Size | License | Quiet% | `p50 \|cp\|` | `zero_dec%` | `MSE` | WDL `[100..200]` / `[300..500]` | `r` | `Sign%` | Scale | `MAE<=1k` | `>=3k%` | Defect Found |
| :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`bt6_2024_01`** | `xushawn/train-binpacks-bt6` / `test80-2024-01...relabel-BT6...binpack` | 8.98 GB | ODbL | 47.8% | **23** | **1.155%** | 0.05540 | `0.630 / 0.753` | +0.798 | 97.6% | **0.260** | 114.5 | 4.21% | Severe soft-zero compression (`1.16%` dec. zeros, `0.26×` scale); caused `−76.5 Elo` at `60%` weight. Use `test80_2024_01` instead! |
| **`bt4_uho_relabel`** | `vondele/master-binpacks_relabel` / `nodes5000pv2_UHO.relabel-BT4-tf13tune.binpack` | 44.15 GB | Unknown | 63.0% | 186 | 0.171% | 0.04120 | `0.610 / 0.748` | +0.896 | 96.1% | 0.736 | 120.8 | **11.24%** | Extreme tail inflation (`11.24% >= 3000 cp`, `p95 = 6069 cp`, `12.89%` all zeros). Use original `nodes5000pv2_UHO`! |
| **`fishpack32`** | `official-stockfish/master-binpacks` / `fishpack32.binpack` | 5.58 GB | ODbL | 65.7% | 133 | **0.519%** | 0.02725 | `0.540 / 0.845` | +0.796 | 97.2% | 0.704 | 131.5 | 0.00% | Elevated decisive zeros (`0.52%`), skewed WDL (`70.5%` draws, `1.2%` black wins), capped tail |

### Tier C — Avoid / License-Restricted

| Dataset | Repo / File | Size | License | Quiet% | `p50 \|cp\|` | `zero_dec%` | `MSE` | WDL `[100..200]` / `[300..500]` | `r` | `Sign%` | Scale | `MAE<=1k` | `>=3k%` | Reason to Skip |
| :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`test90_2025_raw`** | `xushawn/t90-binpacks-raw` / `test90-2025-septonov-69gb6p.binpack` | ~69 GB | Raw Lc0 | 54.7% | 81 | 0.007% | 0.01563 | `0.512 / 0.836` | +0.870 | 93.7% | 0.706 | 111.2 | 1.91% | `2,172` unmerged chunks/4MB, `77.4%` draws, flat `[100..200]` band (`0.512`); **empirically regressed `−107.5 Elo`** & collapsed `l1b[1]` (`1291 → 75`) |
| **`t91_sample`** | `jshriver/t91-binpacks-raw` / `training-run2-test91-20260207-0717.binpack` | 998 files | Raw Lc0 | 58.3% | **49** | 0.247% | 0.04446 | `0.565 / 0.773` | +0.818 | 94.6% | **0.633** | 100.7 | 1.98% | Raw un-rescored Lc0 T91 (`70.8%` draws, soft `0.63×` scale); controlled community evidence showed `−64` to `−100` Elo vs T80 |
| **`fishtest_ltc_2026_11a`** | `xushawn/fishtest-ltc-binpacks` / `ltc-2026-11-a.v6.binpack` | 20.2 GB *(repo)* | **`LGPL-3.0`** | 63.9% | 109 | **0.005%** | 0.06739 | **`0.877 / 1.000`** | +0.880 | **99.3%** | **0.390** | **231.7** | 0.17% | **License:** `LGPL-3.0` (not ODbL/MIT). Also uses modern SF normalized cp scale (`0.39×` — `+100..200 cp` already means `87.7%` win rate!) |

---

## 3. Additional Discovered Datasets (Not Individually Sliced)

Recorded for completeness — **no forensic numbers claimed until sliced and audited**:
- **Self-play shard (`MIT`, local/Drive):** `phase3_v23_selfplay_shuffled.data.zst` (`298,066,963` pure NekoChess `v2.3` DFRC positions, `5,996,944,530` B compressed). Empirically tested in Phase 3 (`55%` weight × `~22` epochs → `−6` to `−35` Elo due to `5k`-node own-engine teacher ceiling & overfitting).
- **`official-stockfish/master-binpacks` (unsliced):** `farseerT74.binpack` (`20.14 GB`), `farseerT76.binpack` (`6.14 GB`), `wrongNNUE_02_d9.binpack` (`5.78 GB`).
- **`linrock/test80-2023` (unsliced older `v6.min`):** `2023-01` (`11.19 GB` zst), `02` (`9.08 GB`), `03` (`12.81 GB`), `04` (`13.10 GB`), `05` (`13.60 GB`), `08` (`6.48 GB`).
- **`linrock/test80-2022` (unsliced `v6-dd.min`):** `2022-04`..`2022-12` (`~90+ GB` zst across 7 months, excluding `2022-08` already audited above).
- **`xushawn/train-binpacks-bt6` (unsliced siblings):** `bt6_2024_02.binpack` (`8.0 GB`), `bt6_2023_12.binpack` (`7.7 GB`) — superseded by clean Stockfish `test80_2024_02` and `test80_2023_12` above.
- **`vondele/master-binpacks_relabel` (unsliced siblings):** BT4 relabels of `dfrc_n5000`, `fishpack32`, `multinet`, `wrongIsRight` (prefer original Stockfish files above).

---

## 4. Recommended Tier-S ODbL Mixes

- **Already Trained — `v3_phase2_xl` (`~133.8 GB` raw, `~30.8B` quiet pos):**
  - `65%` `test80_2024_{03,04,05,06}` + `15%` `nodes5000pv2_UHO` + `10%` `test80_2022_08` + `10%` `dfrc_n5000`
- **Implemented Next Rotation — `v3_phase2_xl_b` (`~153 GB` raw, 10 Tier-S ODbL files):**
  - `22%` `data_pv2_diff100_n5000` (`31.58 GB` — cleanest new pack, `MSE 0.03307`)
  - `18%` `multinet_pv2_diff100_n5000` (`27.64 GB` — `98.2%` sign agreement)
  - `45%` `test80_2024_{01,02}` + `test80_2023_{09,10,11,12}` (`8%` each for `2024_01`, `2024_02`, `2023_12`; `7%` each for `2023_09..11`)
  - `5%` `wrongIsRight_nodes5000pv2` (`7.32 GB` — endgame specialist, `MSE 0.02619`)
  - `10%` `dfrc_n5000` (`37.48 GB` — retains Chess960/DFRC positional regularization)
