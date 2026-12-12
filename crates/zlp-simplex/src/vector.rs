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

//! Compact hybrid sparse/dense vector and cache-aligned bound pair for simplex operations.

use zlp_io::INF;

pub const TINY: f64 = 1e-14;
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

#[derive(Clone, Debug)]
pub struct SparseVec {
    pub size: usize,
    pub count: usize,
    pub array: Vec<f64>,
    pub index: Vec<usize>,
    pub pack_index: Vec<usize>,
    pub pack_value: Vec<f64>,
    pub packed: bool,
    pub marks: Vec<u8>,
}

impl SparseVec {
    pub fn new(size: usize) -> Self {
        Self {
            size,
            count: 0,
            array: vec![0.0; size],
            index: vec![0; size],
            pack_index: vec![0; size],
            pack_value: vec![0.0; size],
            packed: false,
            marks: vec![0; size],
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        if self.count == 0 {
            self.packed = false;
            return;
        }
        if self.count * 4 < self.size {
            let arr = self.array.as_mut_slice();
            for &idx in &self.index[..self.count] {
                arr[idx] = 0.0;
            }
        } else {
            self.array.fill(0.0);
        }
        self.count = 0;
        self.packed = false;
    }

    #[inline]
    pub fn clear_full(&mut self) {
        self.array.fill(0.0);
        self.count = 0;
        self.packed = false;
    }

    #[inline]
    pub fn set_unit(&mut self, idx: usize) {
        self.clear();
        self.array[idx] = 1.0;
        self.index[0] = idx;
        self.count = 1;
        self.packed = false;
    }

    #[inline]
    pub fn copy_from_slice(&mut self, src: &[f64]) {
        debug_assert_eq!(src.len(), self.size);
        let mut cnt = 0usize;
        let arr = self.array.as_mut_slice();
        let idx = self.index.as_mut_slice();
        for (i, &v) in src.iter().enumerate() {
            if v.abs() > TINY {
                arr[i] = v;
                idx[cnt] = i;
                cnt += 1;
            } else {
                arr[i] = 0.0;
            }
        }
        self.count = cnt;
        self.packed = false;
    }

    #[inline]
    pub fn pack(&mut self) {
        let cnt = self.count;
        let arr = self.array.as_slice();
        let idx = &self.index[..cnt];
        let p_idx = &mut self.pack_index[..cnt];
        let p_val = &mut self.pack_value[..cnt];
        for k in 0..cnt {
            let i = idx[k];
            p_idx[k] = i;
            p_val[k] = arr[i];
        }
        self.packed = true;
    }

    #[inline]
    pub fn norm2(&self) -> f64 {
        let mut s = 0.0;
        let arr = self.array.as_slice();
        if self.count * 2 < self.size {
            for &i in &self.index[..self.count] {
                let v = arr[i];
                s += v * v;
            }
        } else {
            for &v in arr {
                s += v * v;
            }
        }
        s
    }

    #[inline]
    pub fn density(&self) -> f64 {
        if self.size == 0 {
            0.0
        } else {
            self.count as f64 / self.size as f64
        }
    }
}
