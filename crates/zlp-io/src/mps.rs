//! Standard MPS file reader (supports ROWS, COLUMNS, RHS, RANGES, BOUNDS, ENDATA).

use crate::INF;
use std::collections::HashMap;
use std::fs::File;
use std::hash::{BuildHasherDefault, Hasher};
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::{Command, Stdio};

#[derive(Default)]
struct FxHasher {
    hash: u64,
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        // MurmurHash3 fmix64 finalizer: bijective full-bit avalanche so
        // sequential 8-byte ASCII MPS names (e.g. R1000000..R2897380) spread
        // uniformly across both SwissTable low-bit buckets (h1) and top-7 h2.
        let mut h = self.hash;
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51afd7ed558ccd);
        h ^= h >> 33;
        h = h.wrapping_mul(0xc4ceb9fe1a85ec53);
        h ^= h >> 33;
        h
    }
    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        const K: u64 = 0x517cc1b727220a95;
        let mut h = self.hash;
        while bytes.len() >= 8 {
            let w = u64::from_ne_bytes(bytes[..8].try_into().unwrap());
            h = (h.rotate_left(5) ^ w).wrapping_mul(K);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let w = u32::from_ne_bytes(bytes[..4].try_into().unwrap()) as u64;
            h = (h.rotate_left(5) ^ w).wrapping_mul(K);
            bytes = &bytes[4..];
        }
        for &b in bytes {
            h = (h.rotate_left(5) ^ (b as u64)).wrapping_mul(K);
        }
        self.hash = h;
    }
}

type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

/// Fast bit-exact parser for common integer MPS coefficients (<= 15 digits,
/// exact in IEEE-754 f64's 53-bit significand), falling back to `str::parse`.
#[inline]
fn parse_mps_f64(s: &str) -> Result<f64, std::num::ParseFloatError> {
    let bytes = s.as_bytes();
    if !bytes.is_empty() && bytes.len() <= 16 {
        let (neg, digits) = match bytes[0] {
            b'-' => (true, &bytes[1..]),
            b'+' => (false, &bytes[1..]),
            _ => (false, bytes),
        };
        if !digits.is_empty() && digits.len() <= 15 {
            let mut acc: u64 = 0;
            let mut all_digits = true;
            for &b in digits {
                let d = b.wrapping_sub(b'0');
                if d > 9 {
                    all_digits = false;
                    break;
                }
                acc = acc * 10 + d as u64;
            }
            if all_digits {
                let v = acc as f64;
                return Ok(if neg { -v } else { v });
            }
        }
    }
    s.parse::<f64>()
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

impl LpModel {
    /// Load a minimization model. MAX objectives are negated internally.
    /// Use `from_mps_file_with_sense` to retain the sign for presentation.
    pub fn from_mps_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        Self::from_mps_file_with_sense(path).map(|(model, _)| model)
    }

    /// Return the internal minimization model and the original objective sign.
    /// Multiply internal objective values by this sign when displaying results.
    pub fn from_mps_file_with_sense<P: AsRef<Path>>(path: P) -> Result<(Self, f64), String> {
        let p = path.as_ref();
        let is_gz = p
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("gz"))
            .unwrap_or(false);
        if is_gz {
            let mut child = Command::new("gzip")
                .arg("-dc")
                .arg(p)
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
                .map_err(|e| format!("Failed to spawn gzip for {:?}: {}", p, e))?;
            let stdout = child
                .stdout
                .take()
                .ok_or_else(|| format!("Failed to capture gzip stdout for {:?}", p))?;
            let reader = BufReader::with_capacity(1 << 20, stdout);
            let res = Self::from_mps_reader_with_sense(reader);
            let status = child
                .wait()
                .map_err(|e| format!("Failed to wait for gzip: {e}"))?;
            if !status.success() {
                return Err(format!("gzip failed for {:?}: {}", p, status));
            }
            res
        } else {
            let file = File::open(p).map_err(|e| format!("Failed to open {:?}: {}", p, e))?;
            let reader = BufReader::with_capacity(1 << 20, file);
            Self::from_mps_reader_with_sense(reader)
        }
    }

    pub fn from_mps_reader<R: BufRead>(reader: R) -> Result<Self, String> {
        Self::from_mps_reader_with_sense(reader).map(|(model, _)| model)
    }

    pub fn from_mps_reader_with_sense<R: BufRead>(mut reader: R) -> Result<(Self, f64), String> {
        let mut obj_sign = 1.0;
        let mut sense_pending = false;
        let mut seen_rows = false;
        let mut seen_columns = false;
        let mut seen_endata = false;
        let parse_sense = |word: &str| match word.to_ascii_uppercase().as_str() {
            "MAX" | "MAXIMIZE" => Ok(-1.0),
            "MIN" | "MINIMIZE" => Ok(1.0),
            _ => Err(format!("Invalid OBJSENSE '{word}'")),
        };

        let mut name = String::new();
        let mut section = Section::None;

        let mut obj_row_name: Option<String> = None;
        let mut row_map: FastMap<String, usize> = FastMap::default();
        let mut row_senses: Vec<RowSense> = Vec::new();

        let mut col_map: FastMap<String, usize> = FastMap::default();
        let mut last_col_name = String::new();
        let mut last_col_idx: Option<usize> = None;
        let mut col_cost: Vec<f64> = Vec::new();
        let mut col_entries: Vec<Vec<(usize, f64)>> = Vec::new();
        let mut col_lb: Vec<f64> = Vec::new();
        let mut col_ub: Vec<f64> = Vec::new();
        let mut col_is_int: Vec<bool> = Vec::new();
        let mut col_in_intorg: Vec<bool> = Vec::new();
        let mut col_has_bound: Vec<bool> = Vec::new();
        let mut col_has_explicit_lb: Vec<bool> = Vec::new();
        let mut in_int_section = false;

        let mut rhs_name: Option<String> = None;
        let mut rhs_vals: Vec<f64> = Vec::new();
        let mut obj_offset = 0.0f64;

        let mut range_name: Option<String> = None;
        let mut row_lb: Vec<f64> = Vec::new();
        let mut row_ub: Vec<f64> = Vec::new();
        let mut rhs_finalized = false;

        let mut bound_name: Option<String> = None;

        let finalize_rhs = |row_senses: &[RowSense],
                            rhs_vals: &[f64],
                            row_lb: &mut Vec<f64>,
                            row_ub: &mut Vec<f64>| {
            row_lb.resize(row_senses.len(), -INF);
            row_ub.resize(row_senses.len(), INF);
            for (i, &sense) in row_senses.iter().enumerate() {
                let r = rhs_vals[i];
                match sense {
                    RowSense::Eq => {
                        row_lb[i] = r;
                        row_ub[i] = r;
                    }
                    RowSense::Le => {
                        row_lb[i] = -INF;
                        row_ub[i] = r;
                    }
                    RowSense::Ge => {
                        row_lb[i] = r;
                        row_ub[i] = INF;
                    }
                }
            }
        };

        let mut line = String::with_capacity(256);
        loop {
            line.clear();
            let nread = reader
                .read_line(&mut line)
                .map_err(|e| format!("I/O error: {}", e))?;
            if nread == 0 {
                break;
            }
            if seen_endata {
                continue;
            }
            let bytes = line.as_bytes();
            let first_byte = bytes[0];
            if first_byte == b'*' || first_byte == b'\n' || first_byte == b'\r' {
                continue;
            }
            if first_byte != b' ' && first_byte != b'\t' {
                if line.trim().is_empty() {
                    continue;
                }
                let mut parts = line.split_whitespace();
                let header = match parts.next() {
                    Some(h) => h,
                    None => continue,
                };
                // Some free-format writers put the OBJSENSE value in column one.
                if section == Section::ObjSense
                    && sense_pending
                    && matches!(header, "MAX" | "MAXIMIZE" | "MIN" | "MINIMIZE")
                {
                    obj_sign = parse_sense(header)?;
                    sense_pending = false;
                    section = Section::None;
                    continue;
                }
                if sense_pending {
                    return Err("Missing OBJSENSE value".into());
                }
                match header {
                    "NAME" => {
                        name = parts.next().unwrap_or("").to_string();
                    }
                    "OBJSENSE" => {
                        if seen_rows {
                            return Err("OBJSENSE must precede ROWS".into());
                        }
                        section = Section::ObjSense;
                        sense_pending = true;
                        if let Some(word) = parts.next() {
                            obj_sign = parse_sense(word)?;
                            sense_pending = false;
                            section = Section::None;
                        }
                    }
                    "ROWS" => {
                        if seen_rows || seen_columns {
                            return Err("Duplicate/out-of-order ROWS".into());
                        }
                        seen_rows = true;
                        section = Section::Rows;
                    }
                    "COLUMNS" => {
                        if !seen_rows || seen_columns {
                            return Err("COLUMNS requires preceding ROWS".into());
                        }
                        seen_columns = true;
                        rhs_vals.resize(row_senses.len(), 0.0);
                        section = Section::Columns;
                    }
                    "RHS" => {
                        if !seen_columns || rhs_finalized {
                            return Err("RHS must follow COLUMNS and precede RANGES/BOUNDS".into());
                        }
                        section = Section::Rhs;
                    }
                    "RANGES" => {
                        if !seen_columns {
                            return Err("RANGES requires preceding COLUMNS".into());
                        }
                        if !rhs_finalized {
                            finalize_rhs(&row_senses, &rhs_vals, &mut row_lb, &mut row_ub);
                            rhs_finalized = true;
                        }
                        section = Section::Ranges;
                    }
                    "BOUNDS" => {
                        if !seen_columns {
                            return Err("BOUNDS requires preceding COLUMNS".into());
                        }
                        if !rhs_finalized {
                            finalize_rhs(&row_senses, &rhs_vals, &mut row_lb, &mut row_ub);
                            rhs_finalized = true;
                        }
                        section = Section::Bounds;
                    }
                    "ENDATA" => {
                        seen_endata = true;
                    }
                    _ => section = Section::None,
                }
                continue;
            }

            // Standard MPS inline comments start at any whitespace-delimited
            // field whose first character is '$'. Parse into a stack buffer to
            // avoid per-line heap allocation.
            let mut tok_buf = [""; 8];
            let mut ntok = 0usize;
            for tok in line.split_whitespace() {
                if tok.starts_with('$') {
                    break;
                }
                if ntok < tok_buf.len() {
                    tok_buf[ntok] = tok;
                    ntok += 1;
                } else {
                    break;
                }
            }
            if ntok == 0 {
                continue;
            }
            let tokens = &tok_buf[..ntok];

            match section {
                Section::ObjSense => {
                    if !sense_pending || tokens.len() != 1 {
                        return Err("Invalid OBJSENSE record".into());
                    }
                    obj_sign = parse_sense(tokens[0])?;
                    sense_pending = false;
                    section = Section::None;
                }
                Section::Rows => {
                    if tokens.len() < 2 {
                        continue;
                    }
                    let sense_str = tokens[0];
                    let rname = tokens[1];
                    match sense_str {
                        "N" => {
                            if obj_row_name.is_none() {
                                obj_row_name = Some(rname.to_string());
                            }
                        }
                        "E" => {
                            let idx = row_senses.len();
                            row_map.insert(rname.to_string(), idx);
                            row_senses.push(RowSense::Eq);
                        }
                        "L" => {
                            let idx = row_senses.len();
                            row_map.insert(rname.to_string(), idx);
                            row_senses.push(RowSense::Le);
                        }
                        "G" => {
                            let idx = row_senses.len();
                            row_map.insert(rname.to_string(), idx);
                            row_senses.push(RowSense::Ge);
                        }
                        _ => {}
                    }
                }
                Section::Columns => {
                    if tokens.len() >= 3 && tokens[1] == "'MARKER'" {
                        if tokens[2] == "'INTORG'" {
                            in_int_section = true;
                        } else if tokens[2] == "'INTEND'" {
                            in_int_section = false;
                        }
                        continue;
                    }
                    let cname = tokens[0];
                    let col_idx = if last_col_idx.is_some() && last_col_name == cname {
                        let idx = last_col_idx.unwrap();
                        if in_int_section {
                            col_is_int[idx] = true;
                            col_in_intorg[idx] = true;
                        }
                        idx
                    } else if let Some(&idx) = col_map.get(cname) {
                        if in_int_section {
                            col_is_int[idx] = true;
                            col_in_intorg[idx] = true;
                        }
                        last_col_name.clear();
                        last_col_name.push_str(cname);
                        last_col_idx = Some(idx);
                        idx
                    } else {
                        let idx = col_cost.len();
                        col_map.insert(cname.to_string(), idx);
                        col_cost.push(0.0);
                        col_entries.push(Vec::new());
                        col_lb.push(0.0);
                        col_ub.push(INF);
                        col_is_int.push(in_int_section);
                        col_in_intorg.push(in_int_section);
                        col_has_bound.push(false);
                        col_has_explicit_lb.push(false);
                        last_col_name.clear();
                        last_col_name.push_str(cname);
                        last_col_idx = Some(idx);
                        idx
                    };
                    let mut p = 1;
                    while p + 1 < tokens.len() {
                        let rname = tokens[p];
                        let val: f64 = parse_mps_f64(tokens[p + 1])
                            .map_err(|_| format!("Invalid float '{}' in COLUMNS", tokens[p + 1]))?;
                        if obj_row_name.as_deref() == Some(rname) {
                            col_cost[col_idx] += val;
                        } else if let Some(&ridx) = row_map.get(rname) {
                            if val != 0.0 {
                                col_entries[col_idx].push((ridx, val));
                            }
                        }
                        p += 2;
                    }
                }
                Section::Rhs => {
                    // Handle both named RHS (tokens[0] is rhs name) and unnamed RHS (2 or 4 tokens where tokens[0] is a row name).
                    let start_p = if tokens.len() % 2 == 1 {
                        let rn = tokens[0];
                        match &rhs_name {
                            None => rhs_name = Some(rn.to_string()),
                            Some(existing) if existing != rn => continue,
                            _ => {}
                        }
                        1
                    } else {
                        0
                    };
                    let mut p = start_p;
                    while p + 1 < tokens.len() {
                        let rname = tokens[p];
                        let val: f64 = parse_mps_f64(tokens[p + 1])
                            .map_err(|_| format!("Invalid float '{}' in RHS", tokens[p + 1]))?;
                        if obj_row_name.as_deref() == Some(rname) {
                            obj_offset = -val;
                        } else if let Some(&ridx) = row_map.get(rname) {
                            rhs_vals[ridx] = val;
                        }
                        p += 2;
                    }
                }
                Section::Ranges => {
                    let start_p = if tokens.len() % 2 == 1 {
                        let rn = tokens[0];
                        match &range_name {
                            None => range_name = Some(rn.to_string()),
                            Some(existing) if existing != rn => continue,
                            _ => {}
                        }
                        1
                    } else {
                        0
                    };
                    let mut p = start_p;
                    while p + 1 < tokens.len() {
                        let rname = tokens[p];
                        let val: f64 = tokens[p + 1]
                            .parse()
                            .map_err(|_| format!("Invalid float '{}' in RANGES", tokens[p + 1]))?;
                        if let Some(&ridx) = row_map.get(rname) {
                            let r = rhs_vals[ridx];
                            match row_senses[ridx] {
                                RowSense::Ge => {
                                    row_lb[ridx] = r;
                                    row_ub[ridx] = r + val.abs();
                                }
                                RowSense::Le => {
                                    row_lb[ridx] = r - val.abs();
                                    row_ub[ridx] = r;
                                }
                                RowSense::Eq => {
                                    if val >= 0.0 {
                                        row_lb[ridx] = r;
                                        row_ub[ridx] = r + val;
                                    } else {
                                        row_lb[ridx] = r + val;
                                        row_ub[ridx] = r;
                                    }
                                }
                            }
                        }
                        p += 2;
                    }
                }
                Section::Bounds => {
                    if tokens.len() < 2 {
                        continue;
                    }
                    let btype = tokens[0];
                    // BOUNDS lines can be:
                    //   <type> <bname> <cname> [val]   (standard)
                    //   <type> <cname> [val]           (unnamed bound set)
                    let (cname, val_opt) = if col_map.contains_key(tokens[1]) {
                        (tokens[1], tokens.get(2).copied())
                    } else {
                        if tokens.len() < 3 {
                            continue;
                        }
                        let bn = tokens[1];
                        match &bound_name {
                            None => bound_name = Some(bn.to_string()),
                            Some(existing) if existing != bn => continue,
                            _ => {}
                        }
                        (tokens[2], tokens.get(3).copied())
                    };
                    let col_idx = match col_map.get(cname) {
                        Some(&idx) => idx,
                        None => continue,
                    };
                    let parse_val = || -> Result<f64, String> {
                        let s =
                            val_opt.ok_or_else(|| format!("Missing bound value for {}", cname))?;
                        s.parse::<f64>()
                            .map_err(|_| format!("Invalid bound value '{}'", s))
                    };
                    match btype {
                        "LO" | "LI" => {
                            col_lb[col_idx] = parse_val()?;
                            col_has_bound[col_idx] = true;
                            col_has_explicit_lb[col_idx] = true;
                            if btype == "LI" {
                                col_is_int[col_idx] = true;
                            }
                        }
                        "UP" | "UI" => {
                            let v = parse_val()?;
                            col_ub[col_idx] = v;
                            col_has_bound[col_idx] = true;
                            if btype == "UI" {
                                col_is_int[col_idx] = true;
                            }
                            if v < 0.0 && !col_has_explicit_lb[col_idx] {
                                col_lb[col_idx] = -INF;
                            }
                        }
                        "FX" => {
                            let v = parse_val()?;
                            col_lb[col_idx] = v;
                            col_ub[col_idx] = v;
                            col_has_bound[col_idx] = true;
                            col_has_explicit_lb[col_idx] = true;
                        }
                        "FR" => {
                            col_lb[col_idx] = -INF;
                            col_ub[col_idx] = INF;
                            col_has_bound[col_idx] = true;
                            col_has_explicit_lb[col_idx] = true;
                        }
                        "MI" => {
                            col_lb[col_idx] = -INF;
                            col_has_bound[col_idx] = true;
                            col_has_explicit_lb[col_idx] = true;
                        }
                        "PL" => {
                            col_ub[col_idx] = INF;
                            col_has_bound[col_idx] = true;
                        }
                        "BV" => {
                            col_lb[col_idx] = 0.0;
                            col_ub[col_idx] = 1.0;
                            col_is_int[col_idx] = true;
                            col_has_bound[col_idx] = true;
                            col_has_explicit_lb[col_idx] = true;
                        }
                        _ => {}
                    }
                }
                Section::None => {}
            }
        }

        if !seen_rows || !seen_columns || !seen_endata || sense_pending {
            return Err("Incomplete MPS: ROWS, COLUMNS and ENDATA are required".into());
        }
        if !rhs_finalized {
            finalize_rhs(&row_senses, &rhs_vals, &mut row_lb, &mut row_ub);
        }

        // Standard MIPLIB2017 MPS INTORG semantics:
        // Columns inside INTORG..INTEND with NO explicit BOUNDS entry default to binary [0, 1].
        // Columns given explicit LI/LO/MI/PL/FR without UP/UI keep upper bound +INF (general integer).
        for c in 0..col_cost.len() {
            if col_in_intorg[c] && !col_has_bound[c] {
                col_ub[c] = 1.0;
            }
        }

        let num_row = row_senses.len();
        let num_col = col_cost.len();
        let mut a_start = Vec::with_capacity(num_col + 1);
        let mut a_index = Vec::new();
        let mut a_value = Vec::new();
        a_start.push(0);
        for entries in col_entries {
            for (r, value) in entries {
                a_index.push(r);
                a_value.push(value);
            }
            a_start.push(a_index.len());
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
        // gzip emits the complete MPS but fails while reading its missing trailer.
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
        || indices.iter().any(|&r| r >= num_row)
        || values.iter().any(|v| !v.is_finite())
    {
        return Err("Invalid CSC structure or nonfinite coefficient".into());
    }
    if (0..num_col).all(|c| {
        let range = starts[c]..starts[c + 1];
        indices[range.clone()].windows(2).all(|w| w[0] < w[1])
            && values[range].iter().all(|&v| v != 0.0)
    }) {
        return Ok(());
    }
    let mut new_starts = Vec::with_capacity(num_col + 1);
    let mut new_indices = Vec::with_capacity(indices.len());
    let mut new_values = Vec::with_capacity(values.len());
    let mut column = Vec::new();
    new_starts.push(0);
    for c in 0..num_col {
        column.clear();
        column.extend((starts[c]..starts[c + 1]).map(|k| (indices[k], values[k])));
        column.sort_by_key(|&(r, _)| r);
        let mut k = 0;
        while k < column.len() {
            let (r, mut sum) = column[k];
            k += 1;
            while k < column.len() && column[k].0 == r {
                sum += column[k].1;
                k += 1;
            }
            if !sum.is_finite() {
                return Err("Nonfinite duplicate CSC sum".into());
            }
            if sum != 0.0 {
                new_indices.push(r);
                new_values.push(sum);
            }
        }
        new_starts.push(new_indices.len());
    }
    *starts = new_starts;
    *indices = new_indices;
    *values = new_values;
    Ok(())
}

#[cfg(test)]
mod bounds_edge_tests {
    use super::*;

    fn parse_mps_str(s: &str) -> LpModel {
        LpModel::from_mps_reader(std::io::BufReader::new(s.as_bytes())).unwrap()
    }

    #[test]
    fn bounds_unnamed_fr_and_explicit_lo_before_negative_up() {
        let unnamed_fr = "\
NAME T
ROWS
 N OBJ
 L R
COLUMNS
 X OBJ 1 R 1
RHS
 RHS1 R 2
BOUNDS
 FR X
ENDATA
";
        let m = parse_mps_str(unnamed_fr);
        assert_eq!(m.col_lb[0], -INF);
        assert_eq!(m.col_ub[0], INF);

        let explicit_lo_then_neg_up = "\
NAME T
ROWS
 N OBJ
 L R
COLUMNS
 X OBJ 1 R 1
RHS
 RHS1 R 2
BOUNDS
 LO BND X 0
 UP BND X -1
ENDATA
";
        let m2 = parse_mps_str(explicit_lo_then_neg_up);
        assert_eq!(m2.col_lb[0], 0.0);
        assert_eq!(m2.col_ub[0], -1.0);

        let neg_up_only = "\
NAME T
ROWS
 N OBJ
 L R
COLUMNS
 X OBJ 1 R 1
RHS
 RHS1 R 2
BOUNDS
 UP BND X -1
ENDATA
";
        let m3 = parse_mps_str(neg_up_only);
        assert_eq!(m3.col_lb[0], -INF);
        assert_eq!(m3.col_ub[0], -1.0);
    }

    #[test]
    fn mps_inline_dollar_comment_ignored() {
        let mps = "NAME test\nROWS\n N OBJ\n L R1\nCOLUMNS\n C1 R1 0 $ empty column\n C2 OBJ 2 R1 1 $comment\nRHS\n RHS1 R1 5 $ rhs note\nENDATA\n";
        let model = LpModel::from_mps_reader(mps.as_bytes()).unwrap();
        assert_eq!(model.num_col, 2);
        assert_eq!(model.num_row, 1);
        assert_eq!(model.col_cost[1], 2.0);
        assert_eq!(model.row_ub[0], 5.0);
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
        assert!(
            t0.elapsed().as_secs_f64() < 2.0,
            "FastMap clustering regression: took {:.3}s",
            t0.elapsed().as_secs_f64()
        );
    }
}
