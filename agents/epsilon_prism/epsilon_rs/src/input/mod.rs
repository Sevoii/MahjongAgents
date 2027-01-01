// SPDX-License-Identifier: GPL-3.0-or-later
//! Slice 5: the Epsilon-Prism input encoder (`prism/input`), from an observation record O to the raw view block the
//! network reads (docs/encoding-format.md).
pub mod agari;
pub mod facts;
pub mod hands;
pub mod schema;
pub mod tokenizer;
pub mod waits;
pub mod writer;

pub use tokenizer::Tokenizer;
pub use writer::{merge_blocks, view_block, Crc32, InputWriter};
