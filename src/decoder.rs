use std::io;

use crate::bpe::TokenId;
use crate::vocabulary::Vocabulary;

pub fn decode(token_ids: &[TokenId], vocab: &Vocabulary) -> io::Result<String> {
    let mut text = String::new();

    for &id in token_ids {
        let token = vocab.id_to_token.get(id as usize).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Invalid token ID: {}", id),
            )
        })?;

        text.push_str(token);
    }

    Ok(text)
}
