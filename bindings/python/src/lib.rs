//! Python owns a frozen Rust model. Only owned inputs enter detached closures.
use neptok::dataset;
use neptok::{
    EncodeOptions, Model, SpecialPolicy, Token, TrainOptions, TrainerBackend, TrainingStats,
};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};
use std::{io, path::PathBuf};

fn error(e: io::Error) -> PyErr {
    match e.kind() {
        io::ErrorKind::InvalidInput | io::ErrorKind::InvalidData => {
            PyValueError::new_err(e.to_string())
        }
        _ => e.into(),
    }
}
fn policy(skip: bool) -> SpecialPolicy {
    if skip {
        SpecialPolicy::Skip
    } else {
        SpecialPolicy::Preserve
    }
}

#[pyclass(frozen, module = "neptok._native")]
struct Native {
    model: Model,
    capacity: usize,
    stats: Option<TrainingStats>,
}

fn pack(rows: Vec<Vec<u32>>) -> (Vec<u8>, Vec<u8>) {
    let mut values = Vec::new();
    let mut offsets = 0u64.to_le_bytes().to_vec();
    for row in rows {
        values.extend(row.into_iter().flat_map(u32::to_le_bytes));
        offsets.extend_from_slice(&((values.len() / 4) as u64).to_le_bytes());
    }
    (values, offsets)
}

type SelectionArgs = (
    Option<usize>,
    u64,
    Option<usize>,
    bool,
    Option<usize>,
    Option<u64>,
);
type Info = (
    usize,
    usize,
    usize,
    u8,
    Option<u32>,
    Option<u32>,
    Option<u32>,
);
#[pymethods]
impl Native {
    #[staticmethod]
    fn load(py: Python<'_>, path: PathBuf, capacity: usize) -> PyResult<Self> {
        let model = py.detach(|| Model::load(&path)).map_err(error)?;
        Ok(Self {
            model: model.with_cache(capacity),
            capacity,
            stats: None,
        })
    }

    #[staticmethod]
    fn train(
        py: Python<'_>,
        path: String,
        budget: (usize, u64),
        workers: usize,
        backend: &str,
        capacity: usize,
        selection: SelectionArgs,
    ) -> PyResult<Self> {
        let (merges, min_frequency) = budget;
        let backend = match backend {
            "reference" => TrainerBackend::Reference,
            "optimized" => TrainerBackend::Optimized,
            _ => {
                return Err(PyValueError::new_err(
                    "backend must be reference or optimized",
                ));
            }
        };
        let options = TrainOptions {
            backend,
            workers,
            merges,
            min_frequency,
            progress: None,
        };
        let (
            vocab_size,
            min_grapheme_frequency,
            max_base_graphemes,
            jsonl,
            max_record_bytes,
            max_input_bytes,
        ) = selection;
        let policy = neptok::Selection {
            vocab_size,
            min_grapheme_frequency,
            max_base_graphemes,
            jsonl,
            max_record_bytes,
            max_input_bytes,
        };
        let (model, stats) = py
            .detach(|| Model::train_selected(&path, options, policy))
            .map_err(error)?;
        Ok(Self {
            model: model.with_cache(capacity),
            capacity,
            stats: Some(stats),
        })
    }

    fn tokenize_file(
        &self,
        py: Python<'_>,
        input: PathBuf,
        dir: PathBuf,
        limits: (usize, usize, usize, usize),
        controls: (bool, bool),
        field: Option<String>,
    ) -> PyResult<String> {
        let (workers, batch_size, batch_bytes, record_bytes) = limits;
        let (bos, eos) = controls;
        let opts = dataset::FileOptions {
            workers,
            batch_size,
            batch_bytes,
            record_bytes,
            controls: EncodeOptions { bos, eos },
            json_field: field,
            progress: None,
        };
        let stats = py
            .detach(|| dataset::tokenize_file(&self.model, &input, &dir, &opts))
            .map_err(error)?;
        serde_json::to_string(&stats).map_err(|e| PyValueError::new_err(e.to_string()))
    }
    fn validate(&self, py: Python<'_>, dir: PathBuf) -> PyResult<String> {
        let stats = py
            .detach(|| dataset::validate(&self.model, &dir))
            .map_err(error)?;
        serde_json::to_string(&stats).map_err(|e| PyValueError::new_err(e.to_string()))
    }
    fn save(&self, py: Python<'_>, path: PathBuf) -> PyResult<()> {
        py.detach(|| self.model.save(&path)).map_err(error)
    }
    fn info(&self) -> Info {
        let m = &self.model;
        let r = m.reserved();
        (
            m.vocab_size(),
            m.native_vocab_size(),
            m.base_vocab_size(),
            m.model_version(),
            r.map(|x| x.bos()),
            r.map(|x| x.eos()),
            r.map(|x| x.pad()),
        )
    }
    fn training_stats(&self) -> Option<String> {
        self.stats.as_ref().map(|s| {
            serde_json::json!({
 "total_seconds":s.total.as_secs_f64(),"bpe_seconds":s.bpe.as_secs_f64(),
 "preprocess_seconds":s.preprocess.as_secs_f64(),"vocabulary_seconds":s.vocabulary.as_secs_f64(),
 "corpus_seconds":s.corpus.as_secs_f64(),"merges":s.merges,"sequences":s.sequences,
 "initial_pairs":s.pairs,"memberships":s.memberships,"heap_peak":s.heap_peak
 }).to_string()
        })
    }
    fn cache_stats(&self, py: Python<'_>) -> (u64, u64, usize) {
        let s = py.detach(|| self.model.encoder().cache_stats());
        (s.hits, s.misses, s.entries)
    }
    fn token_to_id(&self, text: &str) -> Option<u32> {
        self.model.token_to_id(text)
    }
    fn id_to_token(&self, id: u32) -> PyResult<(&'static str, String)> {
        match self.model.id_to_token(id) {
            Some(Token::Text(t)) => Ok(("text", t.into())),
            Some(Token::Byte(b)) => Ok(("byte", b.to_string())),
            Some(Token::Control(t)) => Ok(("control", t.into())),
            None => Err(PyValueError::new_err("token ID outside vocabulary")),
        }
    }

    fn encode(&self, py: Python<'_>, text: String, bos: bool, eos: bool) -> PyResult<Vec<u32>> {
        py.detach(|| {
            self.model
                .encoder()
                .encode_with_options(&text, EncodeOptions { bos, eos })
        })
        .map_err(error)
    }
    fn decode(&self, py: Python<'_>, ids: Vec<u32>, skip: bool) -> PyResult<String> {
        py.detach(|| self.model.decode_with_policy(&ids, policy(skip)))
            .map_err(error)
    }
    fn encode_batch(
        &self,
        py: Python<'_>,
        texts: Vec<String>,
        workers: usize,
        bos: bool,
        eos: bool,
    ) -> PyResult<Vec<Vec<u32>>> {
        py.detach(|| {
            self.model
                .encode_batch(&texts, workers, self.capacity, EncodeOptions { bos, eos })
        })
        .map_err(error)
    }
    fn decode_batch(
        &self,
        py: Python<'_>,
        rows: Vec<Vec<u32>>,
        workers: usize,
        skip: bool,
    ) -> PyResult<Vec<String>> {
        py.detach(|| self.model.decode_batch(&rows, workers, policy(skip)))
            .map_err(error)
    }
    fn packed<'py>(
        &self,
        py: Python<'py>,
        texts: Vec<String>,
        workers: usize,
        bos: bool,
        eos: bool,
    ) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
        let (v, o) = py
            .detach(|| {
                self.model
                    .encode_batch(&texts, workers, self.capacity, EncodeOptions { bos, eos })
                    .map(pack)
            })
            .map_err(error)?;
        Ok((PyBytes::new(py, &v), PyBytes::new(py, &o)))
    }
    fn unpack(
        &self,
        py: Python<'_>,
        values: Vec<u8>,
        offsets: Vec<u8>,
        workers: usize,
        skip: bool,
    ) -> PyResult<Vec<String>> {
        py.detach(|| {
            if !values.len().is_multiple_of(4)
                || !offsets.len().is_multiple_of(8)
                || !offsets.starts_with(&[0; 8])
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "invalid buffers or first offset",
                ));
            }
            let ids: Vec<_> = values
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect();
            let mut start = 0;
            let mut rows = Vec::new();
            for b in offsets.as_chunks::<8>().0.iter().skip(1) {
                let end = usize::try_from(u64::from_le_bytes(*b))
                    .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "offset overflow"))?;
                rows.push(ids.get(start..end).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "invalid offsets")
                })?);
                start = end;
            }
            if start != ids.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "incorrect final offset",
                ));
            }
            self.model.decode_batch(&rows, workers, policy(skip))
        })
        .map_err(error)
    }
}

#[pymodule(gil_used = true)]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Native>()
}
