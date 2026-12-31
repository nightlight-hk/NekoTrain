# AGENTS.md — NekoTrain

Guidelines and invariants for AI agents working in `nightlight-hk/NekoTrain`.

## Repository Status
- **Default branch:** `main` (public, **MIT License**).
- **License hygiene:** Use strictly **ODbL / MIT** training data unless the user explicitly opts into another license (e.g. LGPL-3.0).
- **Companion repos:**
  - `NekoChess` (`../NekoChess`, branch `master`, MIT) — C++20 engine consuming `.neko` v1 weights.
  - `Nekogen` (`../Nekogen`, branch `main`, MIT) — cross-platform `.data` generator.

## Key Files
- `trainer/train_neko.rs` — `jw1912/bullet` CUDA trainer with `MixedDataLoader` (`.binpack` + `.data`), `SourcePicker` (4096-entry O(1) LUT), zero-concat parallel bucket shuffle with buffer recycling, and `EVAL_CHECK|` probes.
- `scripts/export_neko.py` — converts bullet `quantised.bin` → versioned NEKO v1 `.neko` (`--hidden-size 1024` or `2048`, strips bullet's 64-byte alignment trailer, enforces `|l1w| <= 128`).
- `scripts/colab_train.py` — remote Colab runner (loads `/content/train_env.json`, overlaps Rust/CUDA build with dataset download, exports checkpoints async with `gzip -1`, always writes `/content/DONE` on exit/error).
- `scripts/local_train.py` — local `colab` CLI wrapper (default `--gpu T4-hm`, detached background launch + 5-min rotating auto-reconnecting WebSocket log tailer + HTTP `/content/tail_gen` handoff).
- `notebooks/nekochess_colab_train.ipynb` — Colab **Web UI** notebook for **A100 / L4** with automatic Google Drive checkpoint syncing and `runtime.unassign()` auto-shutdown.
- `tests/` — `test_export_neko.py` and `test_phase3_scripts.py`.

## Critical Colab & Cost-Safety Rules
1. **Verify everything locally before touching Colab** (never waste compute units on syntax/borrow-check bugs).
   - Always test Rust closure/loader edits with `rustc --edition 2024 -D warnings` (remember `thread::spawn(move || ...)` captures closures by move — e.g. `make_buckets` must be `move ||`).
2. **A100 / L4 provisioning:** Prefer **`notebooks/nekochess_colab_train.ipynb`** in the Colab Web UI.
   - `google-colab-cli` (`#282`/`#292`) frequently hits HTTP 503 timeouts on `/tun/m/assign` for L4/A100.
   - Never put `colab new` in a tight retry loop (risks Colab abuse detection).
   - `local_train.py` defaults to `--gpu T4-hm` and provides optional `--public-api` to use `colaboratory.googleapis.com`.
3. **Detached execution & Windows safety:**
   - Never run `colab_train.py` synchronously inside a single long Jupyter cell (WebSocket drop → VM reaped ~23m later). Keep detached launch + reconnecting WebSocket tailer + `/content/train_env.json`.
   - In `local_train.py`'s `build_tail_script()`, keep the `os.name == "nt"` `ctypes` `OpenProcess` branch in `pid_alive()` — on Windows, `os.kill(pid, 0)` sends `CTRL_C_EVENT`!
4. **Long runs:** When waiting for a Colab training run, end the turn and let the user wake you up when it finishes. Never burn credits polling in a loop.
5. **Drive backup note:** The `gdrive` plugin CLI has occasionally returned token server `context deadline exceeded`; if so, ask the user to drop `.neko` files into `NekoChess/temp/`.

## Data Mixes & Training Schedule Invariants
- **`LinearWDL { start, end }`:** interpolates `wdl` across `START_SB..END_SB`, **not** `1..FINAL_SB`. On mid-run resume, pass the interpolated `WDL_START` for `START_SB`.
  - Because `target = wdl * result + (1 - wdl) * sigmoid(cp / 400)`, **running MSE loss naturally stays flat or rises as `wdl` increases** — this is normal, not stuck training.
- **`CosineDecayLR`:** decays using `superbatch / FINAL_SB`. Keep `FINAL_SB` consistent across resumed chunks.
- **Lc0 BT6 eval-scale nuance:** `xushawn/train-binpacks-bt6` contains 1-node `QToCentipawns` relabels (`~0.88×` softer than Stockfish search scores). Do **not** weight BT6 at `60%` (compressed eval scale & `-76.5 Elo` regression in `phase3_bt6_sb20`). Cap it at ~`10%` alongside ~`90%` Stockfish search data:
  - `v3_phase1` (ODbL): `50%` `dfrc_n5000` + `20%` `test80` + `20%` `wrongIsRight` + `10%` `bt6_2024_01`
  - `v3_phase2` (ODbL+MIT): `45%` `test80` + `25%` `wrongIsRight` + `15%` `dfrc_n5000` + `10%` `bt6_2024_01` + `5%` pure `v2.3` self-play
- **Exact `.neko` v1 sizes:** `1024` → `15,763,512` B; `2048` → `31,526,968` B (`48`-byte bullet padding stripped).
- **Verified pure `v2.3` self-play artifact:** Drive file ID `1pa39VSRG-MItXDZxS_Z5F3Kse4L4h1lG` (`phase3_v23_selfplay_shuffled.data.zst`, `5,996,944,530` B, zstd SHA-256 `f5108894f3a586c96efb2132fdcce3fdf1dc9837190378010052b443f088c65e`, raw SHA-256 `7838a2756b63cc8ad71a14874343ed5df0817a773bb10352b6c7729692ec01fc`).
- **Expected A100 speed (`HL_SIZE = 2048`):** `~4.4M pos/sec` (`~22.5s / SB`, `~4h 05m` for `640` SBs, `~1.0 / 40.0 GB` VRAM, `~6.7 / 83.5 GB` RAM, `~9.6 units/hr`).

## Local Verification Commands
```powershell
python -m py_compile scripts/local_train.py scripts/colab_train.py scripts/export_neko.py tests/test_export_neko.py tests/test_phase3_scripts.py
python -m unittest discover -s tests -v
python scripts/local_train.py --dry-run
```

## Git & Shell Conventions
- Make **atomic commits** and push to `origin/main` before telling the user to run the Colab Web UI notebook (it clones/pulls `main`).
- Shell is **Windows PowerShell 5.1**: use `;` (never `&&`/`||`) and check `$LASTEXITCODE`.
- Never mix `gh.cmd` and `git` in the same shell command.
