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

        if previous_type != Some(current_type) || current_type == TokenType::Symbol {
            if !current.is_empty() {
                chunks.push(std::mem::take(&mut current));
            }
        }

        current.push_str(grapheme);
        previous_type = Some(current_type);
    }

    if !current.is_empty() {
        chunks.push(current);
    }

    chunks
}
