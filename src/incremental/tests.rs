use super::*;
use crate::bpe::{count_pairs, merge_corpus, train_bpe};

fn vocabulary(tokens: &[&str]) -> Vocabulary {
    Vocabulary {
        id_to_token: tokens.iter().map(|s| s.to_string()).collect(),
        token_to_id: tokens
            .iter()
            .enumerate()
            .map(|(i, s)| (s.to_string(), i as u32))
            .collect(),
        frequencies: Default::default(),
    }
}

fn check(index: &Index, corpus: &TrainingCorpus) {
    assert_eq!(
        &index.rows.iter().cloned().collect::<TrainingCorpus>(),
        corpus
    );
    let counts = count_pairs(corpus).unwrap();
    assert_eq!(counts.len(), index.pairs.len());
    for (pair, count) in counts {
        let state = &index.pairs[&pair];
        assert_eq!(count, state.count);
        let members: HashSet<_> = index
            .rows
            .iter()
            .enumerate()
            .filter(|(_, (row, _))| row.windows(2).any(|w| w == [pair.0, pair.1]))
            .map(|(i, _)| i)
            .collect();
        assert_eq!(state.rows, members);
    }
}

#[test]
fn overlapping_weighted_counts_stale_heap_and_ties() -> io::Result<()> {
    let mut corpus = TrainingCorpus::from([
        (vec![0, 0, 0, 0], 100),
        (vec![0, 0, 1], 100),
        (vec![1, 0], 100),
    ]);
    let mut index = Index::new(corpus.clone())?;
    let vocab = vocabulary(&["a", "b"]);
    assert_eq!(index.pairs[&(0, 0)].count, 400);
    index.heap.push((999, Reverse((1, 1))));
    index.heap.push((500, Reverse((1, 0))));
    assert_eq!(index.best(&vocab, 2).unwrap().0, (0, 0));
    let mut stats = TrainingStats::default();
    index.apply((0, 0), 2, &mut stats)?;
    merge_corpus(&mut corpus, (0, 0), 2)?;
    check(&index, &corpus);
    assert_eq!(index.pairs[&(2, 2)].count, 100);
    assert!(!index.pairs.contains_key(&(0, 0)));
    assert_eq!(
        index.best(&vocabulary(&["a", "b", "aa"]), 2).unwrap().0,
        (1, 0)
    );
    Ok(())
}

#[test]
fn duplicate_text_threshold_empty_heap_and_compaction() -> io::Result<()> {
    let vocab = vocabulary(&["a", "b", "ab"]);
    let mut index = Index::new(TrainingCorpus::from([(vec![0, 1], 10), (vec![1, 0], 3)]))?;
    assert_eq!(index.best(&vocab, 3).unwrap().0, (1, 0));
    assert!(index.best(&vocab, 1).is_none());
    let mut stats = TrainingStats::default();
    index
        .heap
        .extend(std::iter::repeat_n((5, Reverse((0, 1))), 2000));
    index.apply((1, 0), 3, &mut stats)?;
    assert_eq!(stats.rebuilds, 1);
    assert!(index.best(&vocab, 4).is_none());
    assert!(Index::new(TrainingCorpus::new())?.best(&vocab, 1).is_none());
    Ok(())
}

#[test]
fn rising_and_falling_counts_reject_obsolete_priorities() -> io::Result<()> {
    let mut index = Index::new(TrainingCorpus::from([(vec![0, 1], 5), (vec![1, 0], 4)]))?;
    let vocab = vocabulary(&["a", "b"]);
    index.pairs.get_mut(&(0, 1)).unwrap().count = 1;
    index.heap.push((1, Reverse((0, 1))));
    index.pairs.get_mut(&(1, 0)).unwrap().count = 6;
    index.heap.push((6, Reverse((1, 0))));
    assert_eq!(index.best(&vocab, 1).unwrap().1, 6);
    assert!(index.best(&vocab, 2).is_none());
    assert!(Index::new(TrainingCorpus::from([(vec![0, 0, 0], u64::MAX)])).is_err());
    let mut under = Index::new(TrainingCorpus::from([(vec![0, 0], 5)]))?;
    under.pairs.get_mut(&(0, 0)).unwrap().count = 4;
    assert!(
        under
            .apply((0, 0), 1, &mut TrainingStats::default())
            .is_err()
    );
    Ok(())
}

#[test]
fn differential_1000_weighted_corpora_seed_0x504832() -> io::Result<()> {
    let mut state = 0x504832_u64;
    let mut random = |n: u64| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state >> 32) % n
    };
    for case in 0..1000 {
        let names = ["a", "b", "ab", "c", "d", "e", "f", "g"];
        let size = 1 + random(8) as usize;
        let mut corpus = TrainingCorpus::new();
        for _ in 0..random(18) {
            let row = (0..1 + random(14))
                .map(|_| random(size as u64) as u32)
                .collect();
            add(corpus.entry(row).or_default(), 1 + random(10))?;
        }
        let opts = TrainOptions {
            merges: random(18) as usize,
            min_frequency: 1 + random(12),
            ..Default::default()
        };
        let target = size + opts.merges;
        let mut oracle = vocabulary(&names[..size]);
        let mut fast = vocabulary(&names[..size]);
        let mut expected = corpus.clone();
        let rules = train_bpe(
            &mut oracle,
            &mut expected,
            target,
            &opts,
            &mut TrainingStats::default(),
        )?;
        let got = train(
            &mut fast,
            corpus.clone(),
            target,
            &opts,
            &mut TrainingStats::default(),
        )?;
        assert_eq!(rules, got, "case {case}");
        assert_eq!(oracle.id_to_token, fast.id_to_token);
        assert_eq!(oracle.token_to_id, fast.token_to_id);
        let mut index = Index::new(corpus.clone())?;
        let mut vocab = vocabulary(&names[..size]);
        check(&index, &corpus);
        for rule in &rules {
            let (p, count, token) = index.best(&vocab, opts.min_frequency).unwrap();
            assert_eq!((p, count), (rule.pair, rule.frequency));
            assert_eq!(token, oracle.id_to_token[rule.new_id as usize]);
            vocab.token_to_id.insert(token.clone(), rule.new_id);
            vocab.id_to_token.push(token);
            index.apply(p, rule.new_id, &mut TrainingStats::default())?;
            merge_corpus(&mut corpus, p, rule.new_id)?;
            check(&index, &corpus);
        }
        assert_eq!(expected, corpus);
        if rules.len() < opts.merges {
            assert!(index.best(&vocab, opts.min_frequency).is_none());
        }
    }
    Ok(())
}
