// Copyright (c) 2026 Liyan Zhao <i@zly2006.me>
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

//! Canonical LP model, bound pair, basis partition snapshot, and CSC canonicalization.

/// Canonical infinity bound used across LP models and solvers.
pub const INF: f64 = 1e200;

/// Nonbasic movement marker indicating a free nonbasic variable pinned at zero.
pub const NONBASIC_MOVE_FREE: i8 = 2;

/// Linear programming model in column-major (CSC) constraint format.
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

const INF_THRESH: f64 = INF * 0.5;

/// 16-byte lower/upper bound pair (`4` pairs per 64-byte cache line, never
/// straddling a cache-line boundary) to halve random-access cache and TLB misses
/// when reading or updating variable/row bounds together.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds {
    /// Lower bound (`-INF` when unbounded below).
    pub lb: f64,
    /// Upper bound (`+INF` when unbounded above).
    pub ub: f64,
}

const _: () = assert!(size_of::<Bounds>() == 16 && align_of::<Bounds>() == 8);

impl Default for Bounds {
    #[inline(always)]
    fn default() -> Self {
        Self::FREE
    }
}

impl Bounds {
    /// Unbounded free interval `[-INF, +INF]`.
    pub const FREE: Self = Self { lb: -INF, ub: INF };

    /// Construct a bound pair `[lb, ub]`.
    #[inline(always)]
    pub const fn new(lb: f64, ub: f64) -> Self {
        Self { lb, ub }
    }

    /// Whether the lower bound is finite (`lb > -0.5 * INF`).
    #[inline(always)]
    pub fn has_lb(self) -> bool {
        self.lb > -INF_THRESH
    }

    /// Whether the upper bound is finite (`ub < 0.5 * INF`).
    #[inline(always)]
    pub fn has_ub(self) -> bool {
        self.ub < INF_THRESH
    }

    /// Whether both lower and upper bounds are finite.
    #[inline(always)]
    pub fn is_boxed(self) -> bool {
        self.has_lb() && self.has_ub()
    }

    /// Whether neither bound is finite.
    #[inline(always)]
    pub fn is_free(self) -> bool {
        !self.has_lb() && !self.has_ub()
    }

    /// Whether lower and upper bounds are equal (`lb == ub`).
    #[inline(always)]
    pub fn is_fixed(self) -> bool {
        self.lb == self.ub
    }

    /// Bound span `(ub - lb).min(INF)` for BFRT bound-flip capacity.
    #[inline(always)]
    pub fn span(self) -> f64 {
        (self.ub - self.lb).min(INF)
    }

    /// Signed distance outside `[lb, ub]` (positive when violated, `<= 0` when feasible).
    #[inline(always)]
    pub fn violation(self, value: f64) -> f64 {
        (self.lb - value).max(value - self.ub)
    }

    /// Squared bound violation when exceeding `eps`, else `0.0`.
    #[inline(always)]
    pub fn infeas_sq(self, value: f64, eps: f64) -> f64 {
        let viol = self.violation(value);
        if viol > eps { viol * viol } else { 0.0 }
    }
}

/// Vertex basis partition snapshot in `[A I]` coordinates.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct BasisSnapshot {
    pub num_row: usize,
    pub base_index: Vec<usize>,
    pub nonbase_index: Vec<usize>,
    pub nonbasic_move: Vec<i8>,
}

/// Validate and canonicalize a CSC matrix in place (sorted unique row indices,
/// summed duplicate entries, dropped explicit zeros).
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
        || !starts.is_sorted()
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
            indices[s..e].is_sorted_by(|a, b| a < b) && values[s..e].iter().all(|&v| v != 0.0);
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

/// Normalize finite/sentinel LP bounds (`±INF`) to standard IEEE `±infinity`.
#[inline]
pub fn normalize_bound(v: f64) -> f64 {
    if v <= -INF * 0.5 {
        f64::NEG_INFINITY
    } else if v >= INF * 0.5 {
        f64::INFINITY
    } else {
        v
    }
}

/// Validate that `lp` has consistent dimensions, canonical CSC column layout,
/// finite costs/coefficients, and non-empty valid bounds.
pub fn validate_model(lp: &LpModel) -> Result<(), String> {
    let n = lp.num_col;
    let m = lp.num_row;
    if n.checked_add(1) != Some(lp.a_start.len())
        || lp.a_start.first() != Some(&0)
        || lp.a_start.last() != Some(&lp.a_value.len())
        || lp.a_index.len() != lp.a_value.len()
        || lp.col_cost.len() != n
        || lp.col_lb.len() != n
        || lp.col_ub.len() != n
        || lp.row_lb.len() != m
        || lp.row_ub.len() != m
        || !lp.obj_offset.is_finite()
        || lp
            .col_cost
            .iter()
            .chain(&lp.a_value)
            .any(|v| !v.is_finite())
    {
        return Err("invalid model dimensions or nonfinite coefficients".into());
    }
    for j in 0..n {
        let lo = lp.a_start[j];
        let hi = lp.a_start[j + 1];
        if lo > hi || hi > lp.a_value.len() {
            return Err("invalid CSC offsets".into());
        }
        let rows = &lp.a_index[lo..hi];
        if rows.iter().any(|&r| r >= m) || !rows.is_sorted_by(|a, b| a < b) {
            return Err("CSC row IDs must be canonical and in range".into());
        }
    }
    for (&l, &u) in lp
        .col_lb
        .iter()
        .zip(&lp.col_ub)
        .chain(lp.row_lb.iter().zip(&lp.row_ub))
    {
        let (l, u) = (normalize_bound(l), normalize_bound(u));
        if l.is_nan() || u.is_nan() || l > u || l == f64::INFINITY || u == f64::NEG_INFINITY {
            return Err("invalid model bounds".into());
        }
    }
    Ok(())
}
