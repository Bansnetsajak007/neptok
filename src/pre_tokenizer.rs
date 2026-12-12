/*
 * Split text into chunks of letters and marks, decimal digits, or whitespace.
 * Keep symbols in individual chunks and preserve the original spacing.
 *
 * Example input to pre_tokenize
 *   "घर  १२।"
 * Returned chunks (the second chunk contains both spaces)
 *   ["घर", "  ", "१२", "।"]
 */

use unicode_general_category::{GeneralCategory, get_general_category};
use unicode_segmentation::UnicodeSegmentation;

#[derive(Debug, PartialEq, Clone, Copy)]
enum TokenType {
    Word,
    Number,
    Whitespace,
    Symbol,
}

fn classify(grapheme: &str) -> TokenType {
    let ch = grapheme.chars().next().unwrap();

    let category = get_general_category(ch);

    if ch.is_whitespace() {
        TokenType::Whitespace
    } else if category == GeneralCategory::DecimalNumber {
        TokenType::Number
    } else if ch.is_alphabetic()
        || matches!(
            category,
            GeneralCategory::NonspacingMark
                | GeneralCategory::SpacingMark
                | GeneralCategory::EnclosingMark
        )
    {
        TokenType::Word
    } else {
        TokenType::Symbol
    }
}

pub fn pre_tokenize(text: &str) -> Vec<String> {
    let mut chunks: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut previous_type: Option<TokenType> = None;

    for grapheme in text.graphemes(true) {
        let current_type = classify(grapheme);

        if !current.is_empty()
            && (previous_type != Some(current_type) || current_type == TokenType::Symbol)
        {
            chunks.push(std::mem::take(&mut current));
        }

        current.push_str(grapheme);
        previous_type = Some(current_type);
    }

    if !current.is_empty() {
        chunks.push(current);
    }

    chunks
}

/// Borrow the chunk and its already segmented graphemes until the visitor returns.
pub(crate) fn visit_chunks<'a>(
    text: &'a str,
    mut visit: impl FnMut(&'a str, &[&'a str]) -> std::io::Result<()>,
) -> std::io::Result<()> {
    let mut start = 0;
    let mut previous = None;
    let mut parts = Vec::new();
    for (i, grapheme) in text.grapheme_indices(true) {
        let kind = classify(grapheme);
        if i != 0 && (previous != Some(kind) || kind == TokenType::Symbol) {
            visit(&text[start..i], &parts)?;
            start = i;
            parts.clear();
        }
        parts.push(grapheme);
        previous = Some(kind);
    }
    if !parts.is_empty() {
        visit(&text[start..], &parts)?;
    }
    Ok(())
}
