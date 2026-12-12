use crate::TokenId;
use std::io;

/// Format 2 reserves one contiguous suffix after all learned text IDs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReservedTokens {
    first: TokenId,
}

impl ReservedTokens {
    pub(crate) fn new(text_count: usize) -> io::Result<Self> {
        let first = TokenId::try_from(text_count)
            .ok()
            .filter(|&n| n <= TokenId::MAX - 259)
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "no room for reserved IDs")
            })?;
        Ok(Self { first })
    }

    pub fn byte_id(self, byte: u8) -> TokenId {
        self.first + TokenId::from(byte)
    }

    pub fn byte_value(self, id: TokenId) -> Option<u8> {
        u8::try_from(id.checked_sub(self.first)?).ok()
    }

    pub fn bos(self) -> TokenId {
        self.first + 256
    }
    pub fn eos(self) -> TokenId {
        self.first + 257
    }
    pub fn pad(self) -> TokenId {
        self.first + 258
    }

    pub(crate) fn specials(self) -> [(&'static str, TokenId); 3] {
        [
            ("BOS", self.bos()),
            ("EOS", self.eos()),
            ("PAD", self.pad()),
        ]
    }
}
