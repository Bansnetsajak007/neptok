/*
 * Split text into grapheme clusters. A letter and its vowel sign stay together.
 *
 * Example input to segment
 *   "नेपाली"
 * Returned clusters
 *   ["ने", "पा", "ली"]
 */

use unicode_segmentation::UnicodeSegmentation;

pub fn segment(text: &str) -> Vec<&str> {
    text.graphemes(true).collect()
}
