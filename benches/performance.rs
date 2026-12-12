mod inputs;
use neptok::{Model, TrainOptions, TrainerBackend};
use std::{hint::black_box, io, path::Path, time::Instant};

fn report(stage: &str, n: usize) {
    if stage != "merges" {
        println!("{stage}_rss_kib {}", inputs::memory_kib("VmRSS:"));
    } else if n == 100 {
        println!("after100_kib {}", inputs::memory_kib("VmRSS:"));
    }
}

fn train(args: &[String]) -> io::Result<()> {
    let backend = match args[1].as_str() {
        "reference" => TrainerBackend::Reference,
        "optimized" => TrainerBackend::Optimized,
        _ => panic!("unknown benchmark backend"),
    };
    let config = TrainOptions {
        backend,
        workers: args[2].parse().unwrap(),
        merges: args[3].parse().unwrap(),
        progress: Some(report),
        ..Default::default()
    };
    let (model, stats) = Model::train_with_options(&args[4], config)?;
    for (name, duration) in [
        ("preprocess", stats.preprocess),
        ("vocab", stats.vocabulary),
        ("corpus", stats.corpus),
        ("initial", stats.initial),
        ("count", stats.counting),
        ("select", stats.selection),
        ("apply", stats.application),
        ("first_apply", stats.first_apply),
        ("first_select", stats.first_select),
        ("prefix_100", stats.first_100),
        ("bpe", stats.bpe),
        ("total", stats.total),
    ] {
        println!("{name}_ns {}", duration.as_nanos());
    }
    for (name, value) in [
        ("sequences", stats.sequences),
        ("pairs", stats.pairs),
        ("memberships", stats.memberships),
        ("heap_peak", stats.heap_peak),
        ("rebuilds", stats.rebuilds),
        ("affected", stats.affected),
        ("updates", stats.updates),
        ("hwm_kib", inputs::memory_kib("VmHWM:")),
    ] {
        println!("{name} {value}");
    }
    model.save(Path::new(&args[5]))
}

fn infer(args: &[String]) -> io::Result<()> {
    let rows = inputs::records(&args[1], Path::new(&args[2]))?;
    let workers: usize = args[4].parse().unwrap();
    let capacity: usize = args[5].parse().unwrap();
    let start = Instant::now();
    let model = Model::load(Path::new(&args[3]))?;
    let load_ns = start.elapsed().as_nanos();
    let encoder = model.encoder().with_cache(capacity);
    let encode = || {
        rows.iter()
            .map(|s| encoder.encode(black_box(s)))
            .collect::<io::Result<Vec<_>>>()
    };
    let start = Instant::now();
    let ids = match args[0].as_str() {
        "batch" => model.encode_batch(&rows, workers, capacity, Default::default())?,
        "reference" => rows
            .iter()
            .map(|s| encoder.encode_reference(black_box(s), Default::default()))
            .collect::<io::Result<Vec<_>>>()?,
        _ => encode()?,
    };
    let elapsed = start.elapsed().as_nanos();
    let start = Instant::now();
    for line in &ids {
        black_box(model.decode(black_box(line))?);
    }
    let decode_ns = start.elapsed().as_nanos();
    println!("load_ns {load_ns}\ndecode_ns {decode_ns}");
    println!(
        "tokens {}\nbytes {}\nrecords {}",
        ids.iter().map(Vec::len).sum::<usize>(),
        rows.iter().map(String::len).sum::<usize>(),
        rows.len()
    );
    if args[0] == "cache" {
        let cold = encoder.cache_stats();
        println!(
            "cold_ns {elapsed}\ncold_hits {}\ncold_misses {}\ncold_entries {}",
            cold.hits, cold.misses, cold.entries
        );
        drop(ids);
        let start = Instant::now();
        let warm_ids = encode()?;
        println!("warm_ns {}", start.elapsed().as_nanos());
        black_box(warm_ids);
        let warm = encoder.cache_stats();
        println!(
            "warm_hits {}\nwarm_misses {}\nwarm_entries {}",
            warm.hits - cold.hits,
            warm.misses - cold.misses,
            warm.entries
        );
    } else if args[0] == "batch" {
        println!("batch_ns {elapsed}");
    } else {
        println!("encode_ns {elapsed}");
    }
    println!("hwm_kib {}", inputs::memory_kib("VmHWM:"));
    Ok(())
}

fn compare(args: &[String]) -> io::Result<()> {
    use unicode_normalization::UnicodeNormalization;
    let model = Model::load(Path::new(&args[3]))?;
    let reference = Model::load(Path::new(&args[4]))?;
    let rows = inputs::records(&args[1], Path::new(&args[2]))?;
    let enc = model.encoder();
    let old = reference.encoder();
    let cached = model.encoder().with_cache(4096);
    let mut total = 0;
    for batch in rows.chunks(2048) {
        let parallel = model.encode_batch(batch, 4, 128, Default::default())?;
        for (text, ids) in batch.iter().zip(parallel) {
            assert_eq!(old.encode_reference(text, Default::default())?, ids);
            assert_eq!(enc.encode(text)?, ids);
            assert_eq!(cached.encode(text)?, ids);
            let decoded = model.decode(&ids)?;
            assert_eq!(decoded, reference.decode(&ids)?);
            assert_eq!(decoded, text.nfc().collect::<String>());
            total += ids.len();
        }
    }
    println!("identical_records {}\nidentical_ids {total}", rows.len());
    Ok(())
}

fn main() -> io::Result<()> {
    let args: Vec<_> = std::env::args()
        .skip(1)
        .filter(|s| s != "--bench")
        .collect();
    match args.first().map(String::as_str) {
        Some("train") if args.len() == 6 => return train(&args),
        Some("compare") if args.len() == 5 => return compare(&args),
        Some("infer" | "cache" | "reference" | "batch") if args.len() == 6 => return infer(&args),
        None => {}
        _ => {
            return Err(io::Error::other(
                "expected train BACKEND WORKERS BUDGET INPUT OUTPUT, compare SPLIT DIR MODEL REFERENCE, or infer|cache|batch|reference SPLIT DIR MODEL WORKERS CAPACITY",
            ));
        }
    }
    let rows = inputs::records("short", Path::new("."))?;
    for sample in 0..4 {
        for backend in [TrainerBackend::Reference, TrainerBackend::Optimized] {
            let (model, stats) = Model::train_with_options(
                "tests/fixtures/tiny_nepali.txt",
                TrainOptions {
                    backend,
                    ..Default::default()
                },
            )?;
            let encoder = model.encoder();
            let start = Instant::now();
            let ids = rows
                .iter()
                .map(|s| match backend {
                    TrainerBackend::Reference => encoder.encode_reference(s, Default::default()),
                    TrainerBackend::Optimized => encoder.encode(s),
                })
                .collect::<io::Result<Vec<_>>>()?;
            let encode = start.elapsed();
            let start = Instant::now();
            for row in &ids {
                black_box(model.decode(row)?);
            }
            println!(
                "sample {sample} {backend:?} train {:?} encode {encode:?} decode {:?}",
                stats.total,
                start.elapsed()
            );
        }
    }
    Ok(())
}
