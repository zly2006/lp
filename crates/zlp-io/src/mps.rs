//! Standard MPS file reader (ROWS, COLUMNS, RHS, RANGES, BOUNDS, ENDATA).

use crate::INF;
#[cfg(test)]
use std::collections::HashMap;
use std::fs::File;
#[cfg(test)]
use std::hash::{BuildHasherDefault, Hasher};
use std::io::{BufRead, BufReader, ErrorKind};
use std::path::Path;
use std::process::{Command, Stdio};

#[cfg(test)]
#[derive(Default)]
struct FxHasher(u64);

#[cfg(test)]
impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let mut h = self.0;
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51afd7ed558ccd);
        h ^= h >> 33;
        h = h.wrapping_mul(0xc4ceb9fe1a85ec53);
        h ^ (h >> 33)
    }
    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        const K: u64 = 0x517cc1b727220a95;
        let mut h = self.0;
        while bytes.len() >= 8 {
            h = (h.rotate_left(5) ^ u64::from_ne_bytes(bytes[..8].try_into().unwrap()))
                .wrapping_mul(K);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            h = (h.rotate_left(5) ^ u32::from_ne_bytes(bytes[..4].try_into().unwrap()) as u64)
                .wrapping_mul(K);
            bytes = &bytes[4..];
        }
        for &b in bytes {
            h = (h.rotate_left(5) ^ b as u64).wrapping_mul(K);
        }
        self.0 = h;
    }
}

#[cfg(test)]
type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

#[inline]
fn hash_name_bytes(mut bytes: &[u8]) -> u64 {
    const K: u64 = 0x517cc1b727220a95;
    let mut h = bytes.len() as u64;
    while bytes.len() >= 8 {
        h = (h.rotate_left(5) ^ u64::from_ne_bytes(bytes[..8].try_into().unwrap())).wrapping_mul(K);
        bytes = &bytes[8..];
    }
    if bytes.len() >= 4 {
        h = (h.rotate_left(5) ^ u32::from_ne_bytes(bytes[..4].try_into().unwrap()) as u64)
            .wrapping_mul(K);
        bytes = &bytes[4..];
    }
    for &b in bytes {
        h = (h.rotate_left(5) ^ b as u64).wrapping_mul(K);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51afd7ed558ccd);
    h ^ (h >> 33)
}

/// Contiguous byte-arena hash table mapping MPS names (`&[u8]`) to `usize` IDs
/// with zero per-name heap allocations and cache-resident linear probing.
struct NameTable {
    arena: Vec<u8>,
    spans: Vec<usize>,
    vals: Vec<usize>,
    /// Stores `(hash32, entry_idx_plus_1)`. `0` denotes an empty bucket.
    buckets: Vec<(u32, u32)>,
    mask: usize,
}

impl NameTable {
    fn new() -> Self {
        Self {
            arena: Vec::new(),
            spans: vec![0],
            vals: Vec::new(),
            buckets: vec![(0, 0); 64],
            mask: 63,
        }
    }

    #[inline]
    fn name_at(&self, idx: usize) -> &[u8] {
        &self.arena[self.spans[idx]..self.spans[idx + 1]]
    }

    fn grow(&mut self) {
        let new_cap = self.buckets.len() * 2;
        let new_mask = new_cap - 1;
        let mut new_buckets = vec![(0u32, 0u32); new_cap];
        for idx in 0..self.vals.len() {
            let h = hash_name_bytes(self.name_at(idx));
            let tag = (h >> 32) as u32;
            let mut slot = (h as usize) & new_mask;
            while new_buckets[slot].1 != 0 {
                slot = (slot + 1) & new_mask;
            }
            new_buckets[slot] = (tag, (idx + 1) as u32);
        }
        self.buckets = new_buckets;
        self.mask = new_mask;
    }

    #[inline]
    fn get(&self, key: &[u8]) -> Option<usize> {
        let h = hash_name_bytes(key);
        let tag = (h >> 32) as u32;
        let mut slot = (h as usize) & self.mask;
        loop {
            let (btag, idx_p1) = self.buckets[slot];
            if idx_p1 == 0 {
                return None;
            }
            if btag == tag {
                let idx = (idx_p1 - 1) as usize;
                if self.name_at(idx) == key {
                    return Some(self.vals[idx]);
                }
            }
            slot = (slot + 1) & self.mask;
        }
    }

    #[inline]
    fn insert(&mut self, key: &[u8], val: usize) {
        if (self.vals.len() + 1) * 3 >= self.buckets.len() * 2 {
            self.grow();
        }
        let h = hash_name_bytes(key);
        let tag = (h >> 32) as u32;
        let mut slot = (h as usize) & self.mask;
        loop {
            let (btag, idx_p1) = self.buckets[slot];
            if idx_p1 == 0 {
                let idx = self.vals.len();
                self.arena.extend_from_slice(key);
                self.spans.push(self.arena.len());
                self.vals.push(val);
                self.buckets[slot] = (tag, (idx + 1) as u32);
                return;
            }
            if btag == tag {
                let idx = (idx_p1 - 1) as usize;
                if self.name_at(idx) == key {
                    self.vals[idx] = val;
                    return;
                }
            }
            slot = (slot + 1) & self.mask;
        }
    }

    /// Single-lookup lookup-or-insert returning `(value, inserted)`.
    #[inline]
    fn get_or_insert(&mut self, key: &[u8], new_val: usize) -> (usize, bool) {
        if (self.vals.len() + 1) * 3 >= self.buckets.len() * 2 {
            self.grow();
        }
        let h = hash_name_bytes(key);
        let tag = (h >> 32) as u32;
        let mut slot = (h as usize) & self.mask;
        loop {
            let (btag, idx_p1) = self.buckets[slot];
            if idx_p1 == 0 {
                let idx = self.vals.len();
                self.arena.extend_from_slice(key);
                self.spans.push(self.arena.len());
                self.vals.push(new_val);
                self.buckets[slot] = (tag, (idx + 1) as u32);
                return (new_val, true);
            }
            if btag == tag {
                let idx = (idx_p1 - 1) as usize;
                if self.name_at(idx) == key {
                    return (self.vals[idx], false);
                }
            }
            slot = (slot + 1) & self.mask;
        }
    }
}

/// Bit-exact fast-path parser for ASCII integers, decimals, and scientific notation
/// with `<= 15` significant digits and effective decimal exponent in `-22..=22`
/// (Clinger's exact IEEE-754 binary64 fast path: both `acc < 10^15 < 2^53` and
/// `10^|k|` for `|k| <= 22` are exact in `f64`, so a single multiply/divide yields
/// exact IEEE-754 rounding). Delegates everything else to `str::parse::<f64>()`.
#[inline]
fn parse_mps_f64_bytes(b: &[u8]) -> Result<f64, ()> {
    const POW10: [f64; 23] = [
        1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
        1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
    ];
    if !b.is_empty() && b.len() <= 32 {
        let mut i = 0usize;
        let neg = match b[0] {
            b'-' => {
                i = 1;
                true
            }
            b'+' => {
                i = 1;
                false
            }
            _ => false,
        };
        let mut acc = 0u64;
        let mut sig_digits = 0u8;
        let mut any_digit = false;
        let mut saw_dot = false;
        let mut frac_exp = 0i32;
        let mut fast_ok = true;
        let mut has_exp = false;
        while i < b.len() {
            let ch = b[i];
            if ch.is_ascii_digit() {
                any_digit = true;
                let d = (ch - b'0') as u64;
                if acc == 0 {
                    if d != 0 {
                        acc = d;
                        sig_digits = 1;
                    }
                    if saw_dot {
                        frac_exp -= 1;
                    }
                } else if sig_digits < 15 {
                    acc = acc * 10 + d;
                    sig_digits += 1;
                    if saw_dot {
                        frac_exp -= 1;
                    }
                } else if d == 0 {
                    if !saw_dot {
                        frac_exp += 1;
                    }
                } else {
                    fast_ok = false;
                    break;
                }
            } else if ch == b'.' && !saw_dot {
                saw_dot = true;
            } else if ch == b'e' || ch == b'E' {
                has_exp = true;
                i += 1;
                break;
            } else {
                fast_ok = false;
                break;
            }
            i += 1;
        }
        if fast_ok && any_digit {
            let mut exp_val = 0i32;
            if has_exp {
                let mut exp_neg = false;
                if i < b.len() {
                    if b[i] == b'-' {
                        exp_neg = true;
                        i += 1;
                    } else if b[i] == b'+' {
                        i += 1;
                    }
                }
                let mut exp_digits = 0u8;
                while i < b.len() {
                    let ch = b[i];
                    if ch.is_ascii_digit() && exp_digits < 3 {
                        exp_val = exp_val * 10 + (ch - b'0') as i32;
                        exp_digits += 1;
                        i += 1;
                    } else {
                        fast_ok = false;
                        break;
                    }
                }
                if exp_digits == 0 {
                    fast_ok = false;
                } else if exp_neg {
                    exp_val = -exp_val;
                }
            }
            if fast_ok {
                if acc == 0 {
                    return Ok(if neg { -0.0 } else { 0.0 });
                }
                let total_exp = frac_exp + exp_val;
                if (-22..=22).contains(&total_exp) {
                    let v = if total_exp == 0 {
                        acc as f64
                    } else if total_exp > 0 {
                        (acc as f64) * POW10[total_exp as usize]
                    } else {
                        (acc as f64) / POW10[(-total_exp) as usize]
                    };
                    return Ok(if neg { -v } else { v });
                }
            }
        }
    }
    std::str::from_utf8(b)
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .ok_or(())
}

/// Tokenize an ASCII MPS data line on whitespace, stopping at `$` inline comments.
#[inline]
fn tokenize_mps_line<'a>(line: &'a [u8], out: &mut [&'a [u8]; 8]) -> usize {
    let mut i = 0;
    let len = line.len();
    let mut n = 0;
    while i < len {
        while i < len && line[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len || line[i] == b'$' {
            break;
        }
        let start = i;
        while i < len && !line[i].is_ascii_whitespace() {
            i += 1;
        }
        out[n] = &line[start..i];
        n += 1;
        if n == out.len() {
            break;
        }
    }
    n
}

#[inline]
fn parse_sense_bytes(word: &[u8]) -> Result<f64, String> {
    if word.eq_ignore_ascii_case(b"MAX") || word.eq_ignore_ascii_case(b"MAXIMIZE") {
        Ok(-1.0)
    } else if word.eq_ignore_ascii_case(b"MIN") || word.eq_ignore_ascii_case(b"MINIMIZE") {
        Ok(1.0)
    } else {
        Err(format!(
            "Invalid OBJSENSE '{}'",
            String::from_utf8_lossy(word)
        ))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct LpModel {
    pub name: String,
    pub num_row: usize,
    pub num_col: usize,
    pub obj_offset: f64,
    pub col_cost: Vec<f64>,
    pub col_lb: Vec<f64>,
    pub col_ub: Vec<f64>,
    pub col_is_int: Vec<bool>,
    pub row_lb: Vec<f64>,
    pub row_ub: Vec<f64>,
    pub a_start: Vec<usize>,
    pub a_index: Vec<usize>,
    pub a_value: Vec<f64>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Section {
    None,
    ObjSense,
    Rows,
    Columns,
    Rhs,
    Ranges,
    Bounds,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RowSense {
    Eq,
    Le,
    Ge,
}

fn finalize_rhs(senses: &[RowSense], rhs: &[f64], lb: &mut Vec<f64>, ub: &mut Vec<f64>) {
    lb.resize(senses.len(), -INF);
    ub.resize(senses.len(), INF);
    for (i, (&s, &r)) in senses.iter().zip(rhs).enumerate() {
        (lb[i], ub[i]) = match s {
            RowSense::Eq => (r, r),
            RowSense::Le => (-INF, r),
            RowSense::Ge => (r, INF),
        };
    }
}

impl LpModel {
    pub fn from_mps_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        Self::from_mps_file_with_sense(path).map(|(m, _)| m)
    }

    pub fn from_mps_file_with_sense<P: AsRef<Path>>(path: P) -> Result<(Self, f64), String> {
        let p = path.as_ref();
        if p.extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gz"))
        {
            let mut child = Command::new("gzip")
                .args(["-dc"])
                .arg(p)
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
                .map_err(|e| format!("Failed to spawn gzip for {p:?}: {e}"))?;
            let stdout = child
                .stdout
                .take()
                .ok_or_else(|| format!("Failed to capture gzip stdout for {p:?}"))?;
            let res = Self::from_mps_reader_with_sense(BufReader::with_capacity(1 << 20, stdout));
            let st = child
                .wait()
                .map_err(|e| format!("Failed to wait for gzip: {e}"))?;
            if !st.success() {
                return Err(format!("gzip failed for {p:?}: {st}"));
            }
            res
        } else {
            let file = File::open(p).map_err(|e| format!("Failed to open {p:?}: {e}"))?;
            Self::from_mps_reader_with_sense(BufReader::with_capacity(1 << 20, file))
        }
    }

    pub fn from_mps_reader<R: BufRead>(reader: R) -> Result<Self, String> {
        Self::from_mps_reader_with_sense(reader).map(|(m, _)| m)
    }

    pub fn from_mps_reader_with_sense<R: BufRead>(mut reader: R) -> Result<(Self, f64), String> {
        let (mut obj_sign, mut obj_offset) = (1.0f64, 0.0f64);
        let (mut sense_pending, mut seen_rows, mut seen_columns, mut seen_endata) =
            (false, false, false, false);
        let (mut rhs_finalized, mut in_int_section) = (false, false);
        let (mut name, mut section) = (String::new(), Section::None);
        let (mut obj_row, mut rhs_name, mut range_name, mut bound_name): (
            Option<Vec<u8>>,
            Option<Vec<u8>>,
            Option<Vec<u8>>,
            Option<Vec<u8>>,
        ) = (None, None, None, None);

        let mut row_map = NameTable::new();
        let mut row_senses: Vec<RowSense> = Vec::new();
        let (mut rhs_vals, mut row_lb, mut row_ub) = (Vec::new(), Vec::new(), Vec::new());

        let mut col_map = NameTable::new();
        let (mut last_col_name, mut last_col_idx) = (Vec::<u8>::with_capacity(64), None::<usize>);
        let (mut col_cost, mut col_lb, mut col_ub) = (Vec::new(), Vec::new(), Vec::new());
        let (mut col_is_int, mut col_in_intorg, mut col_has_bound, mut col_has_exp_lb) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        // Flat contiguous CSC fast-path; spills to `interleaved` only if columns appear out-of-order.
        let (mut a_start, mut a_index, mut a_value) = (vec![0usize], Vec::new(), Vec::new());
        let mut interleaved: Vec<(usize, usize, f64)> = Vec::new();

        let mut process_line = |line: &[u8]| -> Result<bool, String> {
            if seen_endata || line.is_empty() {
                return Ok(seen_endata);
            }
            let b0 = line[0];
            if matches!(b0, b'*' | b'\n' | b'\r') {
                return Ok(false);
            }
            if b0 != b' ' && b0 != b'\t' {
                let mut hbuf = [&b""[..]; 8];
                let nh = tokenize_mps_line(line, &mut hbuf);
                if nh == 0 {
                    return Ok(false);
                }
                let header = hbuf[0];
                if section == Section::ObjSense
                    && sense_pending
                    && matches!(header, b"MAX" | b"MAXIMIZE" | b"MIN" | b"MINIMIZE")
                {
                    obj_sign = parse_sense_bytes(header)?;
                    sense_pending = false;
                    section = Section::None;
                    return Ok(false);
                }
                if sense_pending {
                    return Err("Missing OBJSENSE value".into());
                }
                match header {
                    b"NAME" => {
                        name = if nh >= 2 {
                            String::from_utf8_lossy(hbuf[1]).into_owned()
                        } else {
                            String::new()
                        };
                    }
                    b"OBJSENSE" => {
                        if seen_rows {
                            return Err("OBJSENSE must precede ROWS".into());
                        }
                        if nh >= 2 {
                            obj_sign = parse_sense_bytes(hbuf[1])?;
                            section = Section::None;
                        } else {
                            sense_pending = true;
                            section = Section::ObjSense;
                        }
                    }
                    b"ROWS" => {
                        if seen_rows || seen_columns {
                            return Err("Duplicate/out-of-order ROWS".into());
                        }
                        seen_rows = true;
                        section = Section::Rows;
                    }
                    b"COLUMNS" => {
                        if !seen_rows || seen_columns {
                            return Err("COLUMNS requires preceding ROWS".into());
                        }
                        seen_columns = true;
                        rhs_vals.resize(row_senses.len(), 0.0);
                        section = Section::Columns;
                    }
                    b"RHS" => {
                        if !seen_columns || rhs_finalized {
                            return Err("RHS must follow COLUMNS and precede RANGES/BOUNDS".into());
                        }
                        section = Section::Rhs;
                    }
                    b"RANGES" | b"BOUNDS" => {
                        if !seen_columns {
                            return Err(format!(
                                "{} requires preceding COLUMNS",
                                String::from_utf8_lossy(header)
                            ));
                        }
                        if !rhs_finalized {
                            finalize_rhs(&row_senses, &rhs_vals, &mut row_lb, &mut row_ub);
                            rhs_finalized = true;
                        }
                        section = if header == b"RANGES" {
                            Section::Ranges
                        } else {
                            Section::Bounds
                        };
                    }
                    b"ENDATA" => seen_endata = true,
                    _ => section = Section::None,
                }
                return Ok(seen_endata);
            }

            let mut tok_buf = [&b""[..]; 8];
            let ntok = tokenize_mps_line(line, &mut tok_buf);
            if ntok == 0 {
                return Ok(false);
            }
            let tokens = &tok_buf[..ntok];

            match section {
                Section::ObjSense => {
                    if !sense_pending || tokens.len() != 1 {
                        return Err("Invalid OBJSENSE record".into());
                    }
                    obj_sign = parse_sense_bytes(tokens[0])?;
                    sense_pending = false;
                    section = Section::None;
                }
                Section::Rows if tokens.len() >= 2 => match tokens[0] {
                    b"N" if obj_row.is_none() => obj_row = Some(tokens[1].to_vec()),
                    b"E" | b"L" | b"G" => {
                        row_map.insert(tokens[1], row_senses.len());
                        row_senses.push(match tokens[0] {
                            b"E" => RowSense::Eq,
                            b"L" => RowSense::Le,
                            _ => RowSense::Ge,
                        });
                    }
                    _ => {}
                },
                Section::Columns => {
                    if tokens.len() >= 3 && tokens[1] == b"'MARKER'" {
                        in_int_section = match tokens[2] {
                            b"'INTORG'" => true,
                            b"'INTEND'" => false,
                            _ => in_int_section,
                        };
                        return Ok(false);
                    }
                    let cname = tokens[0];
                    let col_idx = if last_col_idx.is_some() && last_col_name.as_slice() == cname {
                        let idx = last_col_idx.unwrap();
                        if in_int_section {
                            col_is_int[idx] = true;
                            col_in_intorg[idx] = true;
                        }
                        idx
                    } else {
                        let next_idx = col_cost.len();
                        let (idx, inserted) = col_map.get_or_insert(cname, next_idx);
                        if inserted {
                            col_cost.push(0.0);
                            col_lb.push(0.0);
                            col_ub.push(INF);
                            col_is_int.push(in_int_section);
                            col_in_intorg.push(in_int_section);
                            col_has_bound.push(false);
                            col_has_exp_lb.push(false);
                            a_start.push(a_index.len());
                        } else if in_int_section {
                            col_is_int[idx] = true;
                            col_in_intorg[idx] = true;
                        }
                        last_col_name.clear();
                        last_col_name.extend_from_slice(cname);
                        last_col_idx = Some(idx);
                        idx
                    };
                    let is_tail_col = col_idx + 1 == col_cost.len();
                    let obj_bytes = obj_row.as_deref();
                    let mut p = 1;
                    while p + 1 < tokens.len() {
                        let rname = tokens[p];
                        let val = parse_mps_f64_bytes(tokens[p + 1]).map_err(|()| {
                            format!(
                                "Invalid float '{}' in COLUMNS",
                                String::from_utf8_lossy(tokens[p + 1])
                            )
                        })?;
                        if obj_bytes == Some(rname) {
                            col_cost[col_idx] += val;
                        } else if val != 0.0
                            && let Some(ridx) = row_map.get(rname)
                        {
                            if is_tail_col {
                                a_index.push(ridx);
                                a_value.push(val);
                                *a_start.last_mut().unwrap() = a_index.len();
                            } else {
                                interleaved.push((col_idx, ridx, val));
                            }
                        }
                        p += 2;
                    }
                }
                Section::Rhs | Section::Ranges => {
                    let is_rhs = section == Section::Rhs;
                    let set_name = if is_rhs {
                        &mut rhs_name
                    } else {
                        &mut range_name
                    };
                    let start_p = if tokens.len() % 2 == 1 {
                        let rn = tokens[0];
                        match set_name {
                            None => *set_name = Some(rn.to_vec()),
                            Some(existing) if existing.as_slice() != rn => return Ok(false),
                            _ => {}
                        }
                        1
                    } else {
                        0
                    };
                    let obj_bytes = obj_row.as_deref();
                    let mut p = start_p;
                    while p + 1 < tokens.len() {
                        let rname = tokens[p];
                        let val = parse_mps_f64_bytes(tokens[p + 1]).map_err(|()| {
                            format!("Invalid float '{}'", String::from_utf8_lossy(tokens[p + 1]))
                        })?;
                        if is_rhs {
                            if obj_bytes == Some(rname) {
                                obj_offset = -val;
                            } else if let Some(ridx) = row_map.get(rname) {
                                rhs_vals[ridx] = val;
                            }
                        } else if let Some(ridx) = row_map.get(rname) {
                            let r = rhs_vals[ridx];
                            (row_lb[ridx], row_ub[ridx]) = match row_senses[ridx] {
                                RowSense::Ge => (r, r + val.abs()),
                                RowSense::Le => (r - val.abs(), r),
                                RowSense::Eq => {
                                    if val >= 0.0 {
                                        (r, r + val)
                                    } else {
                                        (r + val, r)
                                    }
                                }
                            };
                        }
                        p += 2;
                    }
                }
                Section::Bounds if tokens.len() >= 2 => {
                    let btype = tokens[0];
                    // Any previously recorded `bound_name` was already verified absent
                    // from `col_map`, avoiding a redundant miss lookup on every line.
                    let (c, cname, val_opt) = if bound_name.as_deref() == Some(tokens[1]) {
                        if tokens.len() < 3 {
                            return Ok(false);
                        }
                        let Some(c) = col_map.get(tokens[2]) else {
                            return Ok(false);
                        };
                        (c, tokens[2], tokens.get(3).copied())
                    } else if let Some(c) = col_map.get(tokens[1]) {
                        (c, tokens[1], tokens.get(2).copied())
                    } else {
                        if tokens.len() < 3 {
                            return Ok(false);
                        }
                        match &bound_name {
                            None => bound_name = Some(tokens[1].to_vec()),
                            Some(ex) if ex.as_slice() != tokens[1] => return Ok(false),
                            _ => {}
                        }
                        let Some(c) = col_map.get(tokens[2]) else {
                            return Ok(false);
                        };
                        (c, tokens[2], tokens.get(3).copied())
                    };
                    let parse_val = || -> Result<f64, String> {
                        let s = val_opt.ok_or_else(|| {
                            format!("Missing bound value for {}", String::from_utf8_lossy(cname))
                        })?;
                        parse_mps_f64_bytes(s).map_err(|()| {
                            format!("Invalid bound value '{}'", String::from_utf8_lossy(s))
                        })
                    };
                    match btype {
                        b"LO" | b"LI" => {
                            col_lb[c] = parse_val()?;
                            col_has_bound[c] = true;
                            col_has_exp_lb[c] = true;
                            col_is_int[c] |= btype == b"LI";
                        }
                        b"UP" | b"UI" => {
                            let v = parse_val()?;
                            col_ub[c] = v;
                            col_has_bound[c] = true;
                            col_is_int[c] |= btype == b"UI";
                            if v < 0.0 && !col_has_exp_lb[c] {
                                col_lb[c] = -INF;
                            }
                        }
                        b"FX" => {
                            let v = parse_val()?;
                            (col_lb[c], col_ub[c]) = (v, v);
                            (col_has_bound[c], col_has_exp_lb[c]) = (true, true);
                        }
                        b"FR" => {
                            (col_lb[c], col_ub[c]) = (-INF, INF);
                            (col_has_bound[c], col_has_exp_lb[c]) = (true, true);
                        }
                        b"MI" => {
                            col_lb[c] = -INF;
                            (col_has_bound[c], col_has_exp_lb[c]) = (true, true);
                        }
                        b"PL" => {
                            col_ub[c] = INF;
                            col_has_bound[c] = true;
                        }
                        b"BV" => {
                            (col_lb[c], col_ub[c]) = (0.0, 1.0);
                            (col_is_int[c], col_has_bound[c], col_has_exp_lb[c]) =
                                (true, true, true);
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
            Ok(false)
        };

        // Zero-copy byte-slice line loop directly over the reader's internal buffer;
        // only lines straddling a chunk boundary spill into `carry`.
        let mut carry = Vec::<u8>::with_capacity(256);
        let mut done = false;
        loop {
            let buf = match reader.fill_buf() {
                Ok(b) => b,
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(format!("I/O error: {e}")),
            };
            if buf.is_empty() {
                if !done && !carry.is_empty() {
                    process_line(&carry)?;
                    carry.clear();
                }
                break;
            }
            let buf_len = buf.len();
            if done {
                // Keep draining to EOF so truncated gzip streams still fail on wait().
                reader.consume(buf_len);
                continue;
            }
            let mut pos = 0usize;
            if !carry.is_empty() {
                if let Some(rel) = buf.iter().position(|&b| b == b'\n') {
                    carry.extend_from_slice(&buf[..rel]);
                    done = process_line(&carry)?;
                    carry.clear();
                    pos = rel + 1;
                } else {
                    carry.extend_from_slice(buf);
                    reader.consume(buf_len);
                    continue;
                }
            }
            while !done && pos < buf_len {
                if let Some(rel) = buf[pos..].iter().position(|&b| b == b'\n') {
                    done = process_line(&buf[pos..pos + rel])?;
                    pos += rel + 1;
                } else {
                    carry.extend_from_slice(&buf[pos..]);
                    break;
                }
            }
            reader.consume(buf_len);
        }

        if !seen_rows || !seen_columns || !seen_endata || sense_pending {
            return Err("Incomplete MPS: ROWS, COLUMNS and ENDATA are required".into());
        }
        if !rhs_finalized {
            finalize_rhs(&row_senses, &rhs_vals, &mut row_lb, &mut row_ub);
        }
        for c in 0..col_cost.len() {
            if col_in_intorg[c] && !col_has_bound[c] {
                col_ub[c] = 1.0;
            }
        }

        let (num_row, num_col) = (row_senses.len(), col_cost.len());
        if !interleaved.is_empty() {
            let mut counts: Vec<usize> =
                (0..num_col).map(|c| a_start[c + 1] - a_start[c]).collect();
            for &(c, _, _) in &interleaved {
                counts[c] += 1;
            }
            let mut ns = Vec::with_capacity(num_col + 1);
            ns.push(0);
            for cnt in &counts {
                ns.push(ns.last().unwrap() + cnt);
            }
            let total = *ns.last().unwrap();
            let (mut ni, mut nv) = (vec![0usize; total], vec![0.0f64; total]);
            let mut cur = ns[..num_col].to_vec();
            for c in 0..num_col {
                for k in a_start[c]..a_start[c + 1] {
                    ni[cur[c]] = a_index[k];
                    nv[cur[c]] = a_value[k];
                    cur[c] += 1;
                }
            }
            for (c, r, v) in interleaved {
                ni[cur[c]] = r;
                nv[cur[c]] = v;
                cur[c] += 1;
            }
            (a_start, a_index, a_value) = (ns, ni, nv);
        }

        canonicalize_csc(num_row, num_col, &mut a_start, &mut a_index, &mut a_value)?;
        for cost in &mut col_cost {
            *cost *= obj_sign;
        }
        obj_offset *= obj_sign;
        if !obj_offset.is_finite() || col_cost.iter().any(|v| !v.is_finite()) {
            return Err("Nonfinite MPS objective".into());
        }
        Ok((
            Self {
                name,
                num_row,
                num_col,
                obj_offset,
                col_cost,
                col_lb,
                col_ub,
                col_is_int,
                row_lb,
                row_ub,
                a_start,
                a_index,
                a_value,
            },
            obj_sign,
        ))
    }
}

pub fn canonicalize_csc(
    num_row: usize,
    num_col: usize,
    starts: &mut Vec<usize>,
    indices: &mut Vec<usize>,
    values: &mut Vec<f64>,
) -> Result<(), String> {
    if starts.len() != num_col.checked_add(1).ok_or("CSC column count overflow")?
        || indices.len() != values.len()
        || starts.first() != Some(&0)
        || starts.last() != Some(&indices.len())
        || starts.windows(2).any(|w| w[0] > w[1])
    {
        return Err("Invalid CSC structure or nonfinite coefficient".into());
    }
    let mut already_canonical = true;
    for c in 0..num_col {
        let s = starts[c];
        let e = starts[c + 1];
        let mut prev: Option<usize> = None;
        for k in s..e {
            let r = indices[k];
            let v = values[k];
            if r >= num_row || !v.is_finite() {
                return Err("Invalid CSC structure or nonfinite coefficient".into());
            }
            if v == 0.0 || prev.is_some_and(|p| p >= r) {
                already_canonical = false;
            }
            prev = Some(r);
        }
    }
    if already_canonical {
        return Ok(());
    }
    let (mut ns, mut ni, mut nv, mut col) = (
        Vec::with_capacity(num_col + 1),
        Vec::with_capacity(indices.len()),
        Vec::with_capacity(values.len()),
        Vec::new(),
    );
    ns.push(0);
    for c in 0..num_col {
        let s = starts[c];
        let e = starts[c + 1];
        let is_col_clean =
            indices[s..e].windows(2).all(|w| w[0] < w[1]) && values[s..e].iter().all(|&v| v != 0.0);
        if is_col_clean {
            ni.extend_from_slice(&indices[s..e]);
            nv.extend_from_slice(&values[s..e]);
            ns.push(ni.len());
            continue;
        }
        col.clear();
        col.extend((s..e).map(|k| (indices[k], values[k])));
        col.sort_unstable_by_key(|&(r, _)| r);
        let mut k = 0;
        while k < col.len() {
            let (r, mut sum) = col[k];
            k += 1;
            while k < col.len() && col[k].0 == r {
                sum += col[k].1;
                k += 1;
            }
            if !sum.is_finite() {
                return Err("Nonfinite duplicate CSC sum".into());
            }
            if sum != 0.0 {
                ni.push(r);
                nv.push(sum);
            }
        }
        ns.push(ni.len());
    }
    (*starts, *indices, *values) = (ns, ni, nv);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    const BOX_MODEL: &str =
        "ROWS\n N OBJ\nCOLUMNS\n X OBJ 1\nRHS\n RHS1 OBJ -3\nBOUNDS\n UP B X 7\nENDATA\n";

    #[test]
    fn parses_all_objective_senses_and_offset() {
        for (sense, sign) in [
            ("MAX", -1.0),
            ("MAXIMIZE", -1.0),
            ("MIN", 1.0),
            ("MINIMIZE", 1.0),
        ] {
            for header in [
                format!("OBJSENSE\n {sense}\n"),
                format!("OBJSENSE {sense}\n"),
                format!("OBJSENSE\n{sense}\n"),
            ] {
                let input = format!("NAME BOX\n{header}{BOX_MODEL}");
                let (model, obj_sign) =
                    LpModel::from_mps_reader_with_sense(input.as_bytes()).unwrap();
                assert_eq!(obj_sign, sign);
                assert_eq!(model.col_cost, [sign]);
                assert_eq!(model.obj_offset, 3.0 * sign);
            }
        }
        let (model, sign) = LpModel::from_mps_reader_with_sense(BOX_MODEL.as_bytes()).unwrap();
        assert_eq!((sign, model.obj_offset), (1.0, 3.0));
    }

    #[test]
    fn rejects_empty_truncated_and_out_of_order_mps_without_panicking() {
        for input in [
            "",
            "* comment\n",
            "NAME X\nENDATA\n",
            "COLUMNS\nENDATA\n",
            "ROWS\n N OBJ\n",
            "ROWS\n N OBJ\nCOLUMNS\n X OBJ 1\n",
            "ROWS\n E R\nRHS\n RHS1 R 1\nCOLUMNS\nENDATA\n",
            "ROWS\n E R\nRANGES\n R1 R 1\nENDATA\n",
            "OBJSENSE\nROWS\nCOLUMNS\nENDATA\n",
            "OBJSENSE\n SIDEWAYS\nROWS\nCOLUMNS\nENDATA\n",
        ] {
            assert!(
                LpModel::from_mps_reader(input.as_bytes()).is_err(),
                "{input}"
            );
        }
    }

    #[test]
    fn rejects_missing_and_corrupt_gzip_even_after_complete_mps() {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "zlp-gzip-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&dir).unwrap();
        let compressed = dir.join("input.mps.gz");
        assert!(LpModel::from_mps_file(&compressed).is_err());
        let plain = dir.join("input.mps");
        std::fs::write(&plain, format!("OBJSENSE MAX\n{BOX_MODEL}")).unwrap();
        let output = Command::new("gzip").arg("-c").arg(&plain).output().unwrap();
        assert!(output.status.success());
        std::fs::write(&compressed, &output.stdout).unwrap();
        let (model, sign) = LpModel::from_mps_file_with_sense(&compressed).unwrap();
        assert_eq!((sign, model.obj_offset), (-1.0, -3.0));
        std::fs::write(&compressed, &output.stdout[..output.stdout.len() - 4]).unwrap();
        assert!(LpModel::from_mps_file(&compressed).is_err());
        std::fs::write(&compressed, b"not a gzip stream").unwrap();
        assert!(LpModel::from_mps_file(&compressed).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn sums_duplicate_rows_costs_and_cancellation() {
        let model = LpModel::from_mps_reader(b"ROWS\n N OBJ\n E R\n E S\nCOLUMNS\n X R 1 R 2\n X R 3 OBJ 1\n X OBJ 2 S 7\n X S -7\nRHS\n RHS1 R 6\nENDATA\n".as_slice()).unwrap();
        assert_eq!(model.a_start, [0, 1]);
        assert_eq!(model.a_index, [0]);
        assert_eq!(model.a_value, [6.0]);
        assert_eq!(model.col_cost, [3.0]);
    }

    #[test]
    fn bounds_unnamed_fr_and_explicit_lo_before_negative_up() {
        let parse = |s: &str| LpModel::from_mps_reader(s.as_bytes()).unwrap();
        let m = parse(
            "NAME T\nROWS\n N OBJ\n L R\nCOLUMNS\n X OBJ 1 R 1\nRHS\n RHS1 R 2\nBOUNDS\n FR X\nENDATA\n",
        );
        assert_eq!((m.col_lb[0], m.col_ub[0]), (-INF, INF));
        let m2 = parse(
            "NAME T\nROWS\n N OBJ\n L R\nCOLUMNS\n X OBJ 1 R 1\nRHS\n RHS1 R 2\nBOUNDS\n LO BND X 0\n UP BND X -1\nENDATA\n",
        );
        assert_eq!((m2.col_lb[0], m2.col_ub[0]), (0.0, -1.0));
        let m3 = parse(
            "NAME T\nROWS\n N OBJ\n L R\nCOLUMNS\n X OBJ 1 R 1\nRHS\n RHS1 R 2\nBOUNDS\n UP BND X -1\nENDATA\n",
        );
        assert_eq!((m3.col_lb[0], m3.col_ub[0]), (-INF, -1.0));
    }

    #[test]
    fn mps_inline_dollar_comment_and_interleaved_columns() {
        let mps = "NAME test\nROWS\n N OBJ\n L R1\n L R2\nCOLUMNS\n C1 R1 1.5 $ c1\n C2 OBJ 2.25 R1 1\n C1 R2 -0.5\nRHS\n RHS1 R1 5 $ rhs\nENDATA\n";
        let m = LpModel::from_mps_reader(mps.as_bytes()).unwrap();
        assert_eq!((m.num_col, m.num_row), (2, 2));
        assert_eq!(m.col_cost[1], 2.25);
        assert_eq!(m.a_start, [0, 2, 3]);
        assert_eq!(m.a_index, [0, 1, 0]);
        assert_eq!(m.a_value, [1.5, -0.5, 1.0]);
    }

    #[test]
    fn fast_map_sequential_8byte_row_names_no_clustering() {
        let t0 = std::time::Instant::now();
        let mut map: FastMap<String, usize> = FastMap::default();
        for i in 0..50_000usize {
            map.insert(format!("R{:07}", 1_000_000 + i), i);
        }
        for i in 0..50_000usize {
            let k = format!("R{:07}", 1_000_000 + i);
            assert_eq!(map.get(k.as_str()), Some(&i));
        }
        assert!(t0.elapsed().as_secs_f64() < 2.0);
    }

    #[test]
    fn parse_mps_f64_bytes_exact_ieee754_parity() {
        let cases = [
            "0",
            "-0",
            "+0",
            "0.0",
            "-0.0",
            "0.0000000000000000000",
            "-0.00000000000000000e+00",
            "1",
            "-1",
            "+1",
            "42",
            "-999999999999999",
            "999999999999999",
            "1.000000000000000e+00",
            "-1.000000000000000E+00",
            "100000000000000000000000",
            "10000000000000000000000",
            "0.5",
            "-0.25",
            "0.1",
            "0.2",
            "0.3",
            "0.000000000000001",
            "0.0000000000000000000001",
            "0.00000000000000000000001",
            "1.23456789012345",
            "1.234567890123456",
            "1.2345678901234567",
            "1.234567890123456789",
            "1.23456789012345e-22",
            "1.23456789012345e+22",
            "1.23456789012345e-23",
            "1.23456789012345e+23",
            "9.00719925474099e+15",
            "9.007199254740993e+15",
            "1.5e-03",
            "-2.5E+02",
            "3.14159265358979e-10",
            "3.14159265358979323846",
            "1e-308",
            "5e-324",
            "1.7976931348623157e+308",
            "1e309",
            "-1e309",
            ".5",
            "-.25",
            "5.",
            "-5.e2",
            "0e0",
            "-0e-10",
            "0e9999",
        ];
        for s in cases {
            let expected: f64 = s.parse().unwrap();
            let got = parse_mps_f64_bytes(s.as_bytes()).unwrap();
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "mismatch on '{s}': got={got:?} ({:#x}), expected={expected:?} ({:#x})",
                got.to_bits(),
                expected.to_bits()
            );
        }
        // Exhaustive check across mantissas and exponents in Clinger fast-path range.
        for mant in [1u64, 3, 7, 10, 1234567, 999_999_999_999_999] {
            for exp in -25i32..=25 {
                for sign in ["", "-"] {
                    let s = format!("{sign}{mant}e{exp}");
                    let expected: f64 = s.parse().unwrap();
                    let got = parse_mps_f64_bytes(s.as_bytes()).unwrap();
                    assert_eq!(got.to_bits(), expected.to_bits(), "mismatch on '{s}'");
                }
            }
        }
        for bad in [
            "", ".", "-.", "+", "-", "1e", "1e+", "1e-", "1.2.3", "abc", "1e2x",
        ] {
            assert!(
                parse_mps_f64_bytes(bad.as_bytes()).is_err(),
                "expected Err on '{bad}'"
            );
        }
    }

    #[test]
    fn zero_copy_reader_handles_tiny_chunk_boundaries_and_name_table() {
        let mps = "NAME tiny_buf\nROWS\n N OBJ\n L R1\n G R2\nCOLUMNS\n C1 R1 1.500000000000000e+00 $ comment\n C2 OBJ 2.25e0 R1 1\n C1 R2 -5.0e-1\nRHS\n RHS1 R1 5.0\nBOUNDS\n LO BND C1 1\n UP BND C1 10\n UP BND C2 4\nENDATA\n";
        let m_full = LpModel::from_mps_reader(mps.as_bytes()).unwrap();
        let m_chunked =
            LpModel::from_mps_reader(BufReader::with_capacity(7, mps.as_bytes())).unwrap();
        assert_eq!(m_full, m_chunked);

        let mut tbl = NameTable::new();
        for i in 0..50_000usize {
            let k = format!("C{:07}", 1_000_000 + i);
            let (v, ins) = tbl.get_or_insert(k.as_bytes(), i);
            assert!(ins);
            assert_eq!(v, i);
        }
        for i in 0..50_000usize {
            let k = format!("C{:07}", 1_000_000 + i);
            assert_eq!(tbl.get(k.as_bytes()), Some(i));
        }
    }
}
