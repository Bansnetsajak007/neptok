use std::io;

use crate::ReservedTokens;
use crate::bpe::TokenId;
use crate::vocabulary::Vocabulary;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecialPolicy {
    /// Render control IDs as `<BOS>`, `<EOS>` and `<PAD>` in the returned string.
    Preserve,
    /// Omit control IDs and keep all ordinary text, including literal markers.
    Skip,
}

pub(crate) fn decode_with_policy(
    ids: &[TokenId],
    vocab: &Vocabulary,
    reserved: Option<ReservedTokens>,
    policy: SpecialPolicy,
) -> io::Result<String> {
    let mut text = String::new();
    let mut remaining = ids;
    while let Some((&id, rest)) = remaining.split_first() {
        if let Some(token) = vocab.id_to_token.get(id as usize) {
            text.push_str(token);
        } else if let Some(layout) = reserved {
            if layout.byte_value(id).is_some() {
                // A control ID always ends a byte run, even when skipped.
                let start = ids.len() - remaining.len();
                let bytes: Vec<u8> = remaining
                    .iter()
                    .map_while(|&i| layout.byte_value(i))
                    .collect();
                let run = std::str::from_utf8(&bytes).map_err(|e| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("invalid UTF-8 at token {}: {e}", start + e.valid_up_to()),
                    )
                })?;
                text.push_str(run);
                remaining = &remaining[bytes.len()..];
                continue;
            }
            let (name, _) = layout
                .specials()
                .into_iter()
                .find(|&(_, token)| token == id)
                .ok_or_else(|| invalid_id(id))?;
            if policy == SpecialPolicy::Preserve {
                text.push('<');
                text.push_str(name);
                text.push('>');
            }
        } else {
            return Err(invalid_id(id));
        }
        remaining = rest;
    }
    Ok(text)
}

fn invalid_id(id: TokenId) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("Invalid token ID: {id}"),
    )
}

pub fn decode(ids: &[TokenId], vocab: &Vocabulary) -> io::Result<String> {
    decode_with_policy(ids, vocab, None, SpecialPolicy::Preserve)
}
