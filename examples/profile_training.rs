//! Linux RSS checkpoints for a second, independent run of the full training arm.
use neptok::{Model, Selection, TrainOptions};
use std::{fs, io, path::Path, time::Instant};

fn snapshot(stage: &str, n: usize) {
    if stage == "merges" && !n.is_multiple_of(1000) {
        return;
    }
    if let Ok(status) = fs::read_to_string("/proc/self/status") {
        for line in status
            .lines()
            .filter(|s| s.starts_with("VmRSS:") || s.starts_with("VmHWM:"))
        {
            println!("{stage} {n} {line}");
        }
    }
}
fn main() -> io::Result<()> {
    snapshot("start", 0);
    let (model, stats) = Model::train_selected(
        "target/p4/train.jsonl",
        TrainOptions {
            workers: 4,
            progress: Some(snapshot),
            ..Default::default()
        },
        Selection {
            jsonl: true,
            vocab_size: Some(16384),
            min_grapheme_frequency: 2,
            max_base_graphemes: Some(4096),
            max_record_bytes: Some(4194304),
            max_input_bytes: Some(1073741824),
        },
    )?;
    println!("{stats:?}");
    snapshot("before-save", 0);
    let start = Instant::now();
    model.save(Path::new("target/p4/profile.json"))?;
    println!("save {:?}", start.elapsed());
    snapshot("saved", 0);
    Ok(())
}
