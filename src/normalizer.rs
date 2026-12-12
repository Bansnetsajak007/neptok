/*
 * Convert input text to Unicode NFC so equivalent character sequences have
 * the same representation. For example, NFC can combine a letter and accent.
 *
 * Example input to normalize (Rust string literal)
 *   "e\u{0301}"  (e followed by a combining acute accent)
 * Returned text
 *   "é"          (one character, U+00E9)
 */

use unicode_normalization::UnicodeNormalization;

pub fn normalize(text: &str) -> String {
    text.nfc().collect()
}
