//! Seeds (decision 0007 §2–3).

use crate::hash::{pcg4d, unit_f32};

/// A 64-bit seed. On the GPU it is two u32 words, `[lo, hi]`.
///
/// Stable seeds (a world's, a tile's, an instance's) and per-frame seeds are both `Seed`s; what
/// differs is what they are derived from (decision 0007 §2).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct Seed(pub u64);

impl Seed {
    /// The low and high words, as a shader receives them.
    pub const fn words(self) -> [u32; 2] {
        [self.0 as u32, (self.0 >> 32) as u32]
    }

    /// A seed from its two words.
    pub const fn from_words(words: [u32; 2]) -> Seed {
        Seed(words[0] as u64 | ((words[1] as u64) << 32))
    }

    /// The four words a derivation produces: two pcg4d rounds over (seed, tag, a), then `b`.
    /// Every input enters once, in its own word (decision 0007 §3).
    #[inline]
    pub const fn mix(self, tag: u32, a: u32, b: u32) -> [u32; 4] {
        let [lo, hi] = self.words();
        let r = pcg4d([lo, hi, tag, a]);
        pcg4d([r[0], r[1], r[2] ^ b, r[3]])
    }

    /// A child seed for domain `tag` and key `(a, b)`. Chain for longer keys.
    #[inline]
    pub const fn derive(self, tag: u32, a: u32, b: u32) -> Seed {
        let s = self.mix(tag, a, b);
        Seed::from_words([s[0], s[1]])
    }

    /// A child seed keyed by a 64-bit value (an id, a coordinate pair packed by the caller).
    #[inline]
    pub const fn derive64(self, tag: u32, key: u64) -> Seed {
        self.derive(tag, key as u32, (key >> 32) as u32)
    }

    /// Four random words for `(tag, a, b)`.
    #[inline]
    pub const fn random(self, tag: u32, a: u32, b: u32) -> [u32; 4] {
        self.mix(tag, a, b)
    }

    /// Four f32 in [0, 1) for `(tag, a, b)`; the GPU twin returns the same bits.
    #[inline]
    pub fn random_unit(self, tag: u32, a: u32, b: u32) -> [f32; 4] {
        self.mix(tag, a, b).map(unit_f32)
    }
}
