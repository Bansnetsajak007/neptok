use std::{fs, io, path::Path};

pub fn records(name: &str, directory: &Path) -> io::Result<Vec<String>> {
    let repeated = |s: &str| vec![s.to_owned(); 4096];
    Ok(match name {
        "short" => repeated("मेरो नाम सजक हो।"),
        "repeat" => repeated("नेपाल नेपाल नेपाल नेपाल"),
        "unique" => (0..4096).map(|i| format!("नेपाल{i}")).collect(),
        "mixed" => repeated("नेपाली AI २०२६ abc"),
        "fallback" => repeated("👩‍💻🦊🧑🏽‍💻Ωλ"),
        "long" => records("validation", directory)?
            .chunks(128)
            .map(|lines| lines.join("\n"))
            .collect(),
        "small" | "medium" => {
            fs::read_to_string(Path::new("target/p2").join(format!("{name}.txt")))?
                .lines()
                .map(str::to_owned)
                .collect()
        }
        "full" => records("train", directory)?,
        split => fs::read_to_string(directory.join(format!("{split}.txt")))?
            .lines()
            .map(str::to_owned)
            .collect(),
    })
}

pub fn memory_kib(field: &str) -> usize {
    fs::read_to_string("/proc/self/status")
        .unwrap_or_default()
        .lines()
        .find(|s| s.starts_with(field))
        .and_then(|s| s.split_whitespace().nth(1)?.parse().ok())
        .unwrap_or_default()
}
