// SPDX-License-Identifier: GPL-3.0-or-later
//! Port of `prism/codec/BitLayout.java` and `BitField.java`: fixed-width records of bit fields packed into `long`
//! words. A layout is built from its fields' value ranges (`min..max`, `count` repeats): each field takes the fewest
//! bits that hold `max - min`, fields are laid out in declaration order, and a field that would cross a unit boundary
//! starts at the next unit. A record is a whole number of units; records of a section follow each other bit for bit.
//!
//! Java's enum-typed fields become a [`FieldSpec`] table (built at start, some ranges are computed) plus an index (`usize`) per field; the words are
//! `u64` (Java's `long`, the same bits). Out-of-range values are `Err` where Java throws `IllegalArgumentException`.

type Res<T> = Result<T, String>;

/// `BitField`: one field's value range and repeat count.
#[derive(Clone, Copy, Debug)]
pub struct FieldSpec {
    pub name: &'static str,
    pub min: i32,
    pub max: i32,
    pub count: i32,
}

impl FieldSpec {
    pub const fn new(name: &'static str, min: i32, max: i32) -> Self {
        FieldSpec { name, min, max, count: 1 }
    }
    pub const fn times(self, count: i32) -> Self {
        FieldSpec { count, ..self }
    }
}

/// `BitLayout`.
#[derive(Debug)]
pub struct BitLayout {
    /// `SchemaDigest.name(type)`, e.g. `ObservationSchema$HeaderBits`.
    name: &'static str,
    fields: Vec<FieldSpec>,
    unit_bits: i32,
    units: i32,
    record_bits: i32,
    record_mask: u64,
    end_bit: i32,
    first: Vec<usize>,
    count: Vec<i32>,
    position: Vec<i32>,
    width: Vec<i32>,
    mask: Vec<u64>,
}

impl BitLayout {
    fn build(name: &'static str, fields: Vec<FieldSpec>, unit_bits: i32, start_bit: i32) -> Res<BitLayout> {
        if ![8, 16, 32, 64].contains(&unit_bits) {
            return Err(format!("unit must be 8, 16, 32 or 64 bits: {unit_bits}"));
        }
        let n = fields.len();
        let mut first = vec![0usize; n];
        let mut count = vec![0i32; n];
        let mut width = vec![0i32; n];
        let mut mask = vec![0u64; n];
        let mut slots = 0usize;
        for (f, field) in fields.iter().enumerate() {
            let span = field.max as i64 - field.min as i64;
            let bits = if span <= 0 { 0 } else { 64 - span.leading_zeros() as i32 };
            if span < 1 || bits > 31 || bits > unit_bits {
                return Err(format!("invalid range {}..{} for {}.{}", field.min, field.max, short(name), field.name));
            }
            if field.count < 1 {
                return Err(format!("invalid count {} for {}.{}", field.count, short(name), field.name));
            }
            first[f] = slots;
            count[f] = field.count;
            width[f] = bits;
            mask[f] = (1u64 << bits) - 1;
            slots += field.count as usize;
        }
        let mut position = vec![0i32; slots];
        let mut bit = start_bit;
        for f in 0..n {
            for repeat in 0..count[f] {
                let unit_end = (bit / unit_bits + 1) * unit_bits;
                if bit + width[f] > unit_end {
                    bit = unit_end;
                }
                position[first[f] + repeat as usize] = bit;
                bit += width[f];
            }
        }
        let units = 1.max((bit + unit_bits - 1) / unit_bits);
        let record_bits = units * unit_bits;
        let record_mask = if record_bits >= 64 { u64::MAX } else { (1u64 << record_bits) - 1 };
        Ok(BitLayout {
            name,
            fields,
            unit_bits,
            units,
            record_bits,
            record_mask,
            end_bit: bit,
            first,
            count,
            position,
            width,
            mask,
        })
    }

    /// `BitLayout.of`.
    pub fn of(name: &'static str, fields: Vec<FieldSpec>, unit_bits: i32) -> Res<BitLayout> {
        Self::build(name, fields, unit_bits, 0)
    }

    /// `BitLayout.following`: a layout whose fields start where `prefix`'s end (same unit), for records that share a
    /// common head.
    pub fn following(prefix: &BitLayout, name: &'static str, fields: Vec<FieldSpec>) -> Res<BitLayout> {
        Self::build(name, fields, prefix.unit_bits, prefix.end_bit)
    }

    pub fn get(&self, words: &[u64], base: usize, record: usize, field: usize) -> Res<i32> {
        let f = self.single(field)?;
        Ok(self.read(words, base, record as i64 * self.record_bits as i64 + self.position[self.first[f]] as i64, f))
    }

    pub fn get_at(&self, words: &[u64], base: usize, record: usize, field: usize, index: i32) -> Res<i32> {
        let slot = self.slot(field, index)?;
        Ok(self.read(words, base, record as i64 * self.record_bits as i64 + self.position[slot] as i64, field))
    }

    pub fn get_all(&self, words: &[u64], base: usize, record: usize, field: usize, values: &mut [i32]) -> Res<()> {
        let repeats = self.count[field] as usize;
        if values.len() < repeats {
            return Err(format!("Range [0, 0 + {repeats}) out of bounds for length {}", values.len()));
        }
        let start = record as i64 * self.record_bits as i64;
        for (repeat, value) in values.iter_mut().enumerate().take(repeats) {
            *value = self.read(words, base, start + self.position[self.first[field] + repeat] as i64, field);
        }
        Ok(())
    }

    /// One whole record (records must not straddle words).
    pub fn record(&self, words: &[u64], base: usize, record: usize) -> Res<u64> {
        self.require_aligned_word()?;
        let bit = record * self.record_bits as usize;
        Ok((words[base + (bit >> 6)] >> (bit & 63)) & self.record_mask)
    }

    pub fn put_record(&self, words: &mut [u64], base: usize, record: usize, word: u64) -> Res<()> {
        self.require_aligned_word()?;
        if word & !self.record_mask != 0 {
            return Err(format!("{} record word has bits beyond {}: {}", short(self.name), self.record_bits, word as i64));
        }
        let bit = record * self.record_bits as usize;
        let index = base + (bit >> 6);
        let shift = bit & 63;
        words[index] = (words[index] & !(self.record_mask << shift)) | (word << shift);
        Ok(())
    }

    pub fn put(&self, words: &mut [u64], base: usize, record: usize, field: usize, value: i32) -> Res<()> {
        let f = self.single(field)?;
        let bit = record as i64 * self.record_bits as i64 + self.position[self.first[f]] as i64;
        self.write(words, base, bit, f, value)
    }

    pub fn put_at(&self, words: &mut [u64], base: usize, record: usize, field: usize, index: i32, value: i32) -> Res<()> {
        let slot = self.slot(field, index)?;
        let bit = record as i64 * self.record_bits as i64 + self.position[slot] as i64;
        self.write(words, base, bit, field, value)
    }

    /// A field of a one-word record.
    pub fn get_word(&self, word: u64, field: usize) -> Res<i32> {
        self.require_single_word()?;
        let f = self.single(field)?;
        Ok(((word >> self.position[self.first[f]]) & self.mask[f]) as i32 + self.fields[f].min)
    }

    /// `with`: `word` with one field of a one-word record replaced.
    pub fn with(&self, word: u64, field: usize, value: i32) -> Res<u64> {
        self.require_single_word()?;
        let f = self.single(field)?;
        let shift = self.position[self.first[f]];
        Ok((word & !(self.mask[f] << shift)) | (self.stored(f, value)? << shift))
    }

    pub fn units(&self) -> i32 {
        self.units
    }
    pub fn unit_bits(&self) -> i32 {
        self.unit_bits
    }
    /// The `long`s that `records` records take.
    pub fn longs(&self, records: i32) -> usize {
        ((records as i64 * self.record_bits as i64 + 63) >> 6) as usize
    }
    pub fn bits(&self, field: usize) -> i32 {
        self.width[field]
    }
    pub fn count(&self, field: usize) -> i32 {
        self.count[field]
    }
    pub fn min(&self, field: usize) -> i32 {
        self.fields[field].min
    }
    pub fn max(&self, field: usize) -> i32 {
        self.fields[field].max
    }

    /// `describe()`: the layout as text, the form `SchemaDigest` hashes (field ranges and bit positions).
    pub fn describe(&self) -> String {
        let mut out = format!("{}{{unit={},units={}", self.name, self.unit_bits, self.units);
        for (f, field) in self.fields.iter().enumerate() {
            out.push_str(&format!(",{}:{}..{}", field.name, field.min, field.max));
            if self.count[f] > 1 {
                out.push_str(&format!("x{}", self.count[f]));
            }
            out.push('@');
            for repeat in 0..self.count[f] as usize {
                if repeat > 0 {
                    out.push('/');
                }
                out.push_str(&self.position[self.first[f] + repeat].to_string());
            }
        }
        out.push('}');
        out
    }

    fn read(&self, words: &[u64], base: usize, bit: i64, f: usize) -> i32 {
        let bit = bit as usize;
        ((words[base + (bit >> 6)] >> (bit & 63)) & self.mask[f]) as i32 + self.fields[f].min
    }

    fn write(&self, words: &mut [u64], base: usize, bit: i64, f: usize, value: i32) -> Res<()> {
        let stored = self.stored(f, value)?;
        let bit = bit as usize;
        let word = base + (bit >> 6);
        let shift = bit & 63;
        words[word] = (words[word] & !(self.mask[f] << shift)) | (stored << shift);
        Ok(())
    }

    fn stored(&self, f: usize, value: i32) -> Res<u64> {
        let spec = &self.fields[f];
        if value < spec.min || value > spec.max {
            return Err(format!("{}.{} is outside {}..{}: {value}", short(self.name), spec.name, spec.min, spec.max));
        }
        Ok((value as i64 - spec.min as i64) as u64)
    }

    fn single(&self, field: usize) -> Res<usize> {
        if self.count[field] != 1 {
            return Err(format!("{}.{} repeats {} times", short(self.name), self.fields[field].name, self.count[field]));
        }
        Ok(field)
    }

    fn slot(&self, field: usize, index: i32) -> Res<usize> {
        if index < 0 || index >= self.count[field] {
            return Err(format!("Index {index} out of bounds for length {}", self.count[field]));
        }
        Ok(self.first[field] + index as usize)
    }

    fn require_single_word(&self) -> Res<()> {
        if self.record_bits > 64 {
            return Err(format!("{} spans {} units", short(self.name), self.units));
        }
        Ok(())
    }

    fn require_aligned_word(&self) -> Res<()> {
        if 64 % self.record_bits != 0 {
            return Err(format!("{} records of {} bits can straddle words", short(self.name), self.record_bits));
        }
        Ok(())
    }
}

/// `Class.getSimpleName()` of a nested enum (`ObservationSchema$HeaderBits` -> `HeaderBits`).
fn short(name: &str) -> &str {
    name.rsplit('$').next().unwrap_or(name)
}
