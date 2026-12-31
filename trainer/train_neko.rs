use std::{
    env,
    fs::File,
    io::{BufReader, Read},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::{SystemTime, UNIX_EPOCH},
};

use bullet_lib::{
    game::{
        inputs::{ChessBucketsMirrored, get_num_buckets},
        outputs::MaterialCount,
    },
    nn::{
        InitSettings, Shape,
        optimiser::{AdamW, AdamWParams},
    },
    trainer::{
        save::SavedFormat,
        schedule::{TrainingSchedule, TrainingSteps, lr, wdl},
        settings::LocalSettings,
    },
    value::ValueTrainerBuilder,
};
use bullet_trainer::reader::DataReader;
use bulletformat::ChessBoard;
use sfbinpack::{
    ChunkReader, TrainingDataEntry,
    chess::{color::Color as SfColor, r#move::MoveType, piecetype::PieceType},
    read_chunk_into,
};

const EVAL_CHECK_FENS: &[&str] = &[
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "2kr3r/ppp2ppp/2n1bn2/3qp3/3P4/2N1BN2/PPP2PPP/2KR3R b - - 0 10",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 1",
    "2rq1rk1/pp1bppbp/2np1np1/8/3NP3/1BN1BP2/PPPQ2PP/2KR3R w - - 3 10",
    "4rrk1/pp1n1pbp/2p3p1/3pP3/3P1P2/2PB1N2/PP3QPP/R3R1K1 b - - 0 16",
    "1r3rk1/2p2ppp/p2p4/1p1Pn3/4P3/P1N2P2/1PP3PP/2KR1B1R w - - 0 20",
    "6k1/5pp1/p2p3p/1p1P4/2p1r3/P1P2P2/1P2R1PP/6K1 b - - 0 30",
    "8/2p2k2/3p4/1p1P4/4R3/2P5/5PP1/3K4 w - - 0 40",
    "8/8/4k3/3p4/3P4/4K3/5P2/8 b - - 0 50",
    "8/1k6/8/2K5/8/8/4Q3/6r1 w - - 0 60",
];

fn env_or<T: std::str::FromStr>(key: &str, default: T) -> T {
    env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

#[derive(Clone, Copy)]
struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Lemire's fast ranged multiply: unbiased-enough, zero 64-bit integer division.
    #[inline(always)]
    fn next_usize_fast(&mut self, upper: usize) -> usize {
        ((u128::from(self.next_u64()) * u128::from(upper as u64)) >> 64) as usize
    }
}

fn sf_quiet_filter(entry: &TrainingDataEntry) -> bool {
    // Cheap scalar checks first to skip the expensive is_checked() attack scan
    // on skip-marked (32002), early-ply, promotion, and capture positions.
    entry.score.unsigned_abs() <= 10_000
        && entry.ply >= 16
        && entry.mv.mtype() == MoveType::Normal
        && entry.pos.piece_at(entry.mv.to()).piece_type() == PieceType::None
        && !entry.pos.is_checked(entry.pos.side_to_move())
}

fn convert_to_bulletformat(entry: &TrainingDataEntry) -> ChessBoard {
    let mut bbs = [0u64; 8];

    let stm = usize::from(entry.pos.side_to_move().ordinal());
    let pc_bb = |pt| {
        entry.pos.pieces_bb_color(SfColor::Black, pt).bits()
            | entry.pos.pieces_bb_color(SfColor::White, pt).bits()
    };

    bbs[0] = entry.pos.pieces_bb(SfColor::White).bits();
    bbs[1] = entry.pos.pieces_bb(SfColor::Black).bits();
    bbs[2] = pc_bb(PieceType::Pawn);
    bbs[3] = pc_bb(PieceType::Knight);
    bbs[4] = pc_bb(PieceType::Bishop);
    bbs[5] = pc_bb(PieceType::Rook);
    bbs[6] = pc_bb(PieceType::Queen);
    bbs[7] = pc_bb(PieceType::King);

    let mut score = entry.score;
    let mut result = f32::from(1 + entry.result) / 2.0;

    if stm > 0 {
        score = -score;
        result = 1.0 - result;
    }

    ChessBoard::from_raw(bbs, stm, score, result).expect("Binpack must be malformed!")
}

#[derive(Clone, Debug)]
struct DataSource {
    path: String,
    weight: f64,
    is_bullet: bool,
}

#[derive(Clone)]
struct MixedDataLoader {
    sources: Vec<DataSource>,
    buffer_size: usize,
    threads: usize,
}

impl MixedDataLoader {
    fn new(sources: Vec<DataSource>, buf_mb: usize, threads: usize) -> Self {
        assert!(!sources.is_empty(), "No data sources provided");
        for s in &sources {
            assert!(
                std::path::Path::new(&s.path).exists(),
                "Data file not found: {}",
                s.path
            );
            assert!(s.weight > 0.0, "Source weight must be > 0: {}", s.path);
        }
        let rec_bytes = std::mem::size_of::<ChessBoard>();
        assert_eq!(rec_bytes, 32);
        let buffer_size = (buf_mb.max(1) * 1024 * 1024 / rec_bytes).max(16_384);
        Self {
            sources,
            buffer_size,
            threads: threads.max(1),
        }
    }
}

fn spawn_binpack_source(
    path: String,
    threads: usize,
    stop: Arc<AtomicBool>,
    tx: mpsc::SyncSender<Vec<ChessBoard>>,
) {
    thread::spawn(move || {
        const IO_BUF_BYTES: usize = 4 * 1024 * 1024;
        let mut reader = BufReader::with_capacity(IO_BUF_BYTES, File::open(&path).expect("open binpack failed"));
        let mut chunks: Vec<Vec<u8>> = Vec::with_capacity(threads);
        let mut chunk = Vec::new();
        let mut decoded_any = false;

        'outer: while !stop.load(Ordering::Relaxed) {
            chunks.clear();
            let mut bytes_read = 0usize;
            const MIN_BATCH_BYTES: usize = 4 * 1024 * 1024;
            const MAX_CHUNKS: usize = 2048;
            while (chunks.len() < threads || bytes_read < MIN_BATCH_BYTES)
                && chunks.len() < MAX_CHUNKS
            {
                match read_chunk_into(&mut reader, &mut chunk) {
                    Ok(true) => {
                        bytes_read += chunk.len();
                        chunks.push(std::mem::take(&mut chunk));
                    }
                    Ok(false) => {
                        if chunks.is_empty() {
                            if !decoded_any {
                                panic!("Binpack yielded zero valid chunks: {path}");
                            }
                            reader = BufReader::with_capacity(
                                IO_BUF_BYTES,
                                File::open(&path).expect("reopen binpack failed"),
                            );
                        }
                        break;
                    }
                    Err(e) => panic!("Error reading binpack {path}: {e:?}"),
                }
            }
            if chunks.is_empty() {
                continue;
            }
            decoded_any = true;

            let batch: Vec<ChessBoard> = if threads <= 1 || chunks.len() == 1 {
                let mut local = Vec::with_capacity(chunks.len() * 128);
                for c in &chunks {
                    let mut cr = ChunkReader::default();
                    while cr.has_next(c) {
                        let entry = cr.next(c);
                        if sf_quiet_filter(&entry) {
                            local.push(convert_to_bulletformat(&entry));
                        }
                    }
                }
                local
            } else {
                let group_size = chunks.len().div_ceil(threads).max(1);
                let batches: Vec<Vec<ChessBoard>> = thread::scope(|s| {
                    let mut handles = Vec::new();
                    for group in chunks.chunks(group_size) {
                        handles.push(s.spawn(move || {
                            let mut local = Vec::with_capacity(group.len() * 128);
                            for c in group {
                                let mut cr = ChunkReader::default();
                                while cr.has_next(c) {
                                    let entry = cr.next(c);
                                    if sf_quiet_filter(&entry) {
                                        local.push(convert_to_bulletformat(&entry));
                                    }
                                }
                            }
                            local
                        }));
                    }
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });
                let total_recs: usize = batches.iter().map(|v| v.len()).sum();
                let mut it = batches.into_iter();
                let mut acc = it.next().unwrap_or_default();
                acc.reserve(total_recs.saturating_sub(acc.len()));
                for mut v in it {
                    acc.append(&mut v);
                }
                acc
            };
            if !batch.is_empty() {
                if tx.send(batch).is_err() {
                    break 'outer;
                }
            }
        }
    });
}

fn spawn_bullet_data_source(
    path: String,
    stop: Arc<AtomicBool>,
    tx: mpsc::SyncSender<Vec<ChessBoard>>,
) {
    thread::spawn(move || {
        const CHUNK_RECS: usize = 65_536; // 2 MiB per chunk (zero extra copy)
        const IO_BUF_BYTES: usize = 4 * 1024 * 1024;
        let rec_bytes = std::mem::size_of::<ChessBoard>();
        assert_eq!(rec_bytes, 32);
        let mut reader = BufReader::with_capacity(IO_BUF_BYTES, File::open(&path).expect("open .data failed"));

        while !stop.load(Ordering::Relaxed) {
            let mut batch = vec![ChessBoard::default(); CHUNK_RECS];
            let byte_cap = CHUNK_RECS * rec_bytes;
            let raw = unsafe {
                std::slice::from_raw_parts_mut(batch.as_mut_ptr().cast::<u8>(), byte_cap)
            };
            let mut filled = 0usize;
            while filled < byte_cap {
                match reader.read(&mut raw[filled..]) {
                    Ok(0) => break,
                    Ok(n) => filled += n,
                    Err(e) => panic!("Error reading .data {path}: {e:?}"),
                }
            }
            let recs = filled / rec_bytes;
            if recs == 0 {
                reader = BufReader::with_capacity(
                    IO_BUF_BYTES,
                    File::open(&path).expect("reopen .data failed"),
                );
                continue;
            }
            batch.truncate(recs);
            if tx.send(batch).is_err() {
                break;
            }
        }
    });
}

fn allocate_source_threads(sources: &[DataSource], total_threads: usize) -> Vec<usize> {
    let bullet_count = sources.iter().filter(|s| s.is_bullet).count();
    let binpack_total_w: f64 = sources.iter().filter(|s| !s.is_bullet).map(|s| s.weight).sum();
    // Reserve minimal threads for zero-copy .data readers so .binpack decoders get the CPU budget.
    let binpack_budget = total_threads.saturating_sub(bullet_count.min(2)).max(1);
    sources
        .iter()
        .map(|s| {
            if s.is_bullet {
                1
            } else if binpack_total_w > 0.0 {
                ((binpack_budget as f64) * (s.weight / binpack_total_w))
                    .round()
                    .max(1.0) as usize
            } else {
                1
            }
        })
        .collect()
}

const SOURCE_LUT_BITS: u32 = 12;
const SOURCE_LUT_LEN: usize = 1 << SOURCE_LUT_BITS; // 4096
const SOURCE_LUT_MASK: u64 = (SOURCE_LUT_LEN - 1) as u64;

enum SourcePicker {
    Lut(Box<[u8; SOURCE_LUT_LEN]>),
    Cdf(Vec<u64>),
}

impl SourcePicker {
    fn new(weights: &[f64]) -> Self {
        let total_w: f64 = weights.iter().sum();
        let can_lut = weights.len() <= 256
            && weights.iter().all(|&w| (w / total_w) >= 0.005);
        if can_lut {
            let mut lut = Box::new([0u8; SOURCE_LUT_LEN]);
            let mut acc = 0.0;
            let mut cur = 0usize;
            for (idx, &w) in weights.iter().enumerate() {
                acc += w / total_w;
                let end = if idx + 1 == weights.len() {
                    SOURCE_LUT_LEN
                } else {
                    (acc * SOURCE_LUT_LEN as f64).round() as usize
                }
                .clamp(cur, SOURCE_LUT_LEN);
                for slot in &mut lut[cur..end] {
                    *slot = idx as u8;
                }
                cur = end;
            }
            for slot in &mut lut[cur..] {
                *slot = (weights.len() - 1) as u8;
            }
            Self::Lut(lut)
        } else {
            let mut cdf = Vec::with_capacity(weights.len());
            let mut acc = 0.0;
            for (idx, &w) in weights.iter().enumerate() {
                acc += w / total_w;
                let thr = if idx + 1 == weights.len() {
                    u64::MAX
                } else {
                    (acc * (u64::MAX as f64)) as u64
                };
                cdf.push(thr);
            }
            Self::Cdf(cdf)
        }
    }

    #[inline(always)]
    fn pick(&self, r: u64) -> usize {
        match self {
            Self::Lut(lut) => lut[(r & SOURCE_LUT_MASK) as usize] as usize,
            Self::Cdf(cdf) => {
                let mut i = 0;
                while i + 1 < cdf.len() && r > cdf[i] {
                    i += 1;
                }
                i
            }
        }
    }
}

fn parallel_shuffle_buckets_in_place(buckets: &mut [Vec<ChessBoard>], seed: u64) {
    let n_buckets = buckets.len().max(1);
    let chunk_size = n_buckets.div_ceil(8).max(1);

    thread::scope(|s| {
        let mut handles = Vec::new();
        for (chunk_idx, slice) in buckets.chunks_mut(chunk_size).enumerate() {
            handles.push(s.spawn(move || {
                for (offset, bucket) in slice.iter_mut().enumerate() {
                    let b_idx = chunk_idx * chunk_size + offset;
                    let mut rng = XorShift64::new(
                        seed.wrapping_add((b_idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                    );
                    for i in (1..bucket.len()).rev() {
                        let j = rng.next_usize_fast(i + 1);
                        bucket.swap(i, j);
                    }
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    });
}

impl DataReader<ChessBoard> for MixedDataLoader {
    fn read_chunks<F: FnMut(&[ChessBoard]) -> bool>(&self, _skip_count: usize, mut f: F) {
        let sources = self.sources.clone();
        let buffer_size = self.buffer_size;
        let threads = self.threads;
        let stop = Arc::new(AtomicBool::new(false));
        let stop_mixer = stop.clone();

        let num_buckets = (threads.max(2) * 2).next_power_of_two().clamp(4, 32);
        let bucket_mask = (num_buckets - 1) as u64;
        let mean_per_bucket = buffer_size.div_ceil(num_buckets);
        let bucket_cap = mean_per_bucket + (mean_per_bucket / 16).max(256);
        let make_buckets = move || -> Vec<Vec<ChessBoard>> {
            (0..num_buckets)
                .map(|_| Vec::with_capacity(bucket_cap))
                .collect()
        };

        // Pass shuffled L3-hot bucket Vecs directly without concatenating into a 256 MB flat Vec.
        let (out_tx, out_rx) = mpsc::sync_channel::<Vec<Vec<ChessBoard>>>(2);
        let (recycle_tx, recycle_rx) = mpsc::sync_channel::<Vec<Vec<ChessBoard>>>(4);
        for _ in 0..3 {
            let _ = recycle_tx.send(make_buckets());
        }

        let mixer_handle = thread::spawn(move || {
            let n_src = sources.len();
            let weights: Vec<f64> = sources.iter().map(|s| s.weight).collect();
            let picker = SourcePicker::new(&weights);

            let src_threads = allocate_source_threads(&sources, threads);
            let mut rxs = Vec::with_capacity(n_src);
            for (s, st) in sources.iter().zip(src_threads.iter().copied()) {
                let (tx, rx) = mpsc::sync_channel::<Vec<ChessBoard>>(16);
                if s.is_bullet {
                    spawn_bullet_data_source(s.path.clone(), stop_mixer.clone(), tx);
                } else {
                    spawn_binpack_source(s.path.clone(), st, stop_mixer.clone(), tx);
                }
                rxs.push(rx);
            }

            let mut queues: Vec<Vec<ChessBoard>> = vec![Vec::new(); n_src];
            let mut cursors: Vec<usize> = vec![0; n_src];

            let seed = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0xCAFE_BABE_DEAD_BEEF);
            let mut rng = XorShift64::new(seed);

            while !stop_mixer.load(Ordering::Relaxed) {
                let mut buckets = recycle_rx.try_recv().unwrap_or_else(|_| make_buckets());
                for b in &mut buckets {
                    b.clear();
                }
                for _ in 0..buffer_size {
                    if stop_mixer.load(Ordering::Relaxed) {
                        return;
                    }
                    let r = rng.next_u64();
                    let idx = picker.pick(r);
                    if cursors[idx] >= queues[idx].len() {
                        match rxs[idx].recv() {
                            Ok(next) => {
                                queues[idx] = next;
                                cursors[idx] = 0;
                            }
                            Err(_) => return,
                        }
                    }
                    let b_idx = ((r >> SOURCE_LUT_BITS) & bucket_mask) as usize;
                    buckets[b_idx].push(queues[idx][cursors[idx]]);
                    cursors[idx] += 1;
                }

                let b_seed = rng.next_u64();
                parallel_shuffle_buckets_in_place(&mut buckets, b_seed);

                if out_tx.send(buckets).is_err() {
                    break;
                }
            }
        });

        while let Ok(buckets) = out_rx.recv() {
            let mut done = false;
            for b in &buckets {
                if !b.is_empty() && f(b) {
                    done = true;
                    break;
                }
            }
            let _ = recycle_tx.try_send(buckets);
            if done {
                stop.store(true, Ordering::Relaxed);
                break;
            }
        }
        stop.store(true, Ordering::Relaxed);
        drop(out_rx);
        let _ = mixer_handle.join();
    }
}

fn parse_sources() -> Vec<DataSource> {
    let default_fmt = env::var("DATA_FORMAT").unwrap_or_else(|_| "auto".to_string());
    if let Ok(specs) = env::var("DATA_SPECS") {
        let trimmed = specs.trim();
        if !trimmed.is_empty() {
            return trimmed
                .split(',')
                .filter_map(|item| {
                    let item = item.trim();
                    if item.is_empty() {
                        return None;
                    }
                    let (path, weight) = match item.rsplit_once(':') {
                        Some((p, w)) if w.parse::<f64>().is_ok() => {
                            (p.trim().to_string(), w.parse::<f64>().unwrap())
                        }
                        _ => (item.to_string(), 1.0),
                    };
                    let is_bullet = default_fmt == "bullet"
                        || (default_fmt == "auto" && path.ends_with(".data"));
                    Some(DataSource { path, weight, is_bullet })
                })
                .collect();
        }
    }

    let raw = env::var("DATA_FILES").expect("Set DATA_SPECS=path:weight,... or DATA_FILES=file1,file2");
    raw.split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|path| {
            let is_bullet =
                default_fmt == "bullet" || (default_fmt == "auto" && path.ends_with(".data"));
            DataSource {
                path: path.to_string(),
                weight: 1.0,
                is_bullet,
            }
        })
        .collect()
}

fn main() {
    let sources = parse_sources();
    println!("Loaded {} data source(s):", sources.len());
    for s in &sources {
        println!(
            "  - {} (weight={:.4}, format={})",
            s.path,
            s.weight,
            if s.is_bullet { "bullet" } else { "sfbinpack" }
        );
    }

    let net_id = env::var("NET_ID").unwrap_or_else(|_| "nekochess_phase1".to_string());
    let out_dir = env::var("OUT_DIR").unwrap_or_else(|_| "checkpoints".to_string());
    let resume_path = env::var("RESUME_PATH").ok().filter(|s| !s.is_empty());

    let hl_size: usize = env_or("HL_SIZE", 1024);
    let batch_size: usize = env_or("BATCH_SIZE", 16_384);
    let batches_per_sb: usize = env_or("BATCHES_PER_SB", 6_104);
    let start_sb: usize = env_or("START_SB", 1);
    let end_sb: usize = env_or("END_SB", 640);
    let final_sb: usize = env_or("FINAL_SB", end_sb);
    let init_lr: f32 = env_or("INIT_LR", 0.001);
    let final_lr: f32 = env_or("FINAL_LR", 0.0001);
    // In bullet: target = wdl * game_result + (1 - wdl) * sigmoid(cp / 400)
    // wdl 0.25 -> 75% Stockfish eval, annealing to wdl 0.50 -> 50% / 50%.
    let wdl_start: f32 = env_or("WDL_START", 0.25);
    let wdl_end: f32 = env_or("WDL_END", 0.50);
    let save_rate: usize = env_or("SAVE_RATE", 20);
    let threads: usize = env_or("THREADS", 4);
    let buf_mb: usize = env_or("BUF_MB", 256);
    let batch_queue_size: usize = env_or("BATCH_QUEUE_SIZE", 128);
    let eval_fens: bool = env_or("EVAL_FENS", 0usize) != 0;

    const NUM_OUTPUT_BUCKETS: usize = 8;
    // Matches src/nnue.h KING_BUCKET[64] exactly (mirrored files a-d, ranks 1-8)
    #[rustfmt::skip]
    const BUCKET_LAYOUT: [usize; 32] = [
        0, 1, 2, 3, // rank 1
        4, 4, 5, 5, // rank 2
        6, 6, 7, 7, // rank 3
        8, 8, 8, 8, // rank 4
        8, 8, 8, 8, // rank 5
        9, 9, 9, 9, // rank 6
        9, 9, 9, 9, // rank 7
        9, 9, 9, 9, // rank 8
    ];
    const NUM_INPUT_BUCKETS: usize = get_num_buckets(&BUCKET_LAYOUT);
    assert_eq!(NUM_INPUT_BUCKETS, 10);

    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(ChessBucketsMirrored::new(BUCKET_LAYOUT))
        .output_buckets(MaterialCount::<NUM_OUTPUT_BUCKETS>)
        .save_format(&[
            // Fold factoriser weights into each king bucket before quantising to i16 (QA=255)
            SavedFormat::id("l0w")
                .transform(|store, weights| {
                    let factoriser = store.get("l0f").values.f32().repeat(NUM_INPUT_BUCKETS);
                    weights.into_iter().zip(factoriser).map(|(a, b)| a + b).collect()
                })
                .round()
                .quantise::<i16>(255),
            SavedFormat::id("l0b").round().quantise::<i16>(255),
            SavedFormat::id("l1w").round().quantise::<i16>(64).transpose(),
            SavedFormat::id("l1b").round().quantise::<i16>(255 * 64),
        ])
        .loss_fn(|output, target| output.sigmoid().squared_error(target))
        .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
            let l0f = builder.new_weights("l0f", Shape::new(hl_size, 768), InitSettings::Zeroed);
            let expanded_factoriser = l0f.repeat(NUM_INPUT_BUCKETS);

            let mut l0 = builder.new_affine("l0", 768 * NUM_INPUT_BUCKETS, hl_size);
            l0.weights = l0.weights + expanded_factoriser;

            let l1 = builder.new_affine("l1", 2 * hl_size, NUM_OUTPUT_BUCKETS);

            let stm_hidden = l0.forward(stm_inputs).screlu();
            let ntm_hidden = l0.forward(ntm_inputs).screlu();
            let hidden_layer = stm_hidden.concat(ntm_hidden);
            l1.forward(hidden_layer).select(output_buckets)
        });

    // Clamp l0/l0f for QA=255 accumulator safety and l1w so |round(w*64)| <= 127 <= 128 (SCReLU overflow fix)
    let l0_clip = AdamWParams { max_weight: 0.99, min_weight: -0.99, ..Default::default() };
    let l1_clip = AdamWParams { max_weight: 1.98, min_weight: -1.98, ..Default::default() };
    trainer.optimiser.set_params_for_weight("l0w", l0_clip);
    trainer.optimiser.set_params_for_weight("l0f", l0_clip);
    trainer.optimiser.set_params_for_weight("l1w", l1_clip);
    trainer.optimiser.set_params_for_weight("l1b", l1_clip);

    if let Some(ref ckpt) = resume_path {
        println!("Resuming checkpoint from {ckpt}");
        trainer.load_from_checkpoint(ckpt);
    }

    let schedule = TrainingSchedule {
        net_id,
        eval_scale: 400.0,
        steps: TrainingSteps {
            batch_size,
            batches_per_superbatch: batches_per_sb,
            start_superbatch: start_sb,
            end_superbatch: end_sb,
        },
        wdl_scheduler: wdl::LinearWDL { start: wdl_start, end: wdl_end },
        lr_scheduler: lr::CosineDecayLR {
            initial_lr: init_lr,
            final_lr,
            final_superbatch: final_sb,
        },
        save_rate,
    };

    let settings = LocalSettings {
        threads,
        test_set: None,
        output_directory: &out_dir,
        batch_queue_size,
    };

    let loader = MixedDataLoader::new(sources, buf_mb, threads);
    trainer.run(&schedule, &settings, &loader);

    if eval_fens {
        for fen in EVAL_CHECK_FENS {
            let cp = 400.0 * trainer.eval(fen);
            println!("EVAL_CHECK|{fen}|{cp:.4}");
        }
    }
}
