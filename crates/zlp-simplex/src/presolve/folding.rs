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

use super::{INF_THRESH, Instant, exact_product, expired, splitmix64};
use crate::mps::LpModel;
use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasherDefault, Hash, Hasher};

#[derive(Default)]
struct FastHasher(u64);

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        splitmix64(self.0)
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        const K: u64 = 0x517cc1b727220a95;
        let mut h = self.0;
        let mut b = bytes;
        while b.len() >= 8 {
            let w = u64::from_ne_bytes(b[..8].try_into().unwrap());
            h = (h.rotate_left(5) ^ w).wrapping_mul(K);
            b = &b[8..];
        }
        for &byte in b {
            h = (h.rotate_left(5) ^ byte as u64).wrapping_mul(K);
        }
        self.0 = h;
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        const K: u64 = 0x517cc1b727220a95;
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(K);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
}

type FastHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FastHasher>>;

struct RowCsr {
    start: Vec<usize>,
    col: Vec<u32>,
    val: Vec<f64>,
}

impl RowCsr {
    fn from_model(model: &LpModel, deadline: Option<Instant>) -> Option<Self> {
        let mut start = vec![0usize; model.num_row + 1];
        for &r in &model.a_index {
            start[r + 1] += 1;
        }
        for r in 0..model.num_row {
            start[r + 1] += start[r];
        }
        let nnz = model.a_value.len();
        let mut col = vec![0u32; nnz];
        let mut val = vec![0.0f64; nnz];
        let mut cursor = start[..model.num_row].to_vec();
        for c in 0..model.num_col {
            if c % 512 == 0 && expired(deadline) {
                return None;
            }
            let c_u32 = c as u32;
            for k in model.a_start[c]..model.a_start[c + 1] {
                let r = model.a_index[k];
                let pos = cursor[r];
                cursor[r] = pos + 1;
                col[pos] = c_u32;
                val[pos] = model.a_value[k];
            }
        }
        Some(Self { start, col, val })
    }
}

pub(super) struct FoldedModel {
    pub model: LpModel,
    pub rows: FoldedRows,
    pub column_classes: Vec<usize>,
}

#[derive(Clone, Debug)]
pub(super) struct FoldedRows {
    pub classes: Vec<usize>,
    pub dual_divisor: Vec<f64>,
}

struct Partition {
    colors: Vec<usize>,
    representatives: Vec<usize>,
}

impl Partition {
    fn new<K: Eq + Hash>(keys: impl Iterator<Item = K>, deadline: Option<Instant>) -> Option<Self> {
        let hint = keys.size_hint().0;
        let mut seen = FastHashMap::default();
        let mut representatives = Vec::new();
        let mut colors = Vec::with_capacity(hint);
        for (node, key) in keys.enumerate() {
            if node % 1024 == 0 && expired(deadline) {
                return None;
            }
            let color = *seen.entry(key).or_insert_with(|| {
                let color = representatives.len();
                representatives.push(node);
                color
            });
            colors.push(color);
        }
        Some(Self {
            colors,
            representatives,
        })
    }

    fn count(&self) -> usize {
        self.representatives.len()
    }
}

/// Fold an equitable partition of the constraint graph. The coefficient
/// multisets between pairs of classes are identical at every node in the same
/// class. Consequently, averaging the columns of any feasible point within
/// their classes also averages the row activities within their classes.
/// This preserves all bounds and the objective, including for unbounded LPs.
pub(super) fn fold(model: &LpModel, deadline: Option<Instant>) -> Option<FoldedModel> {
    if expired(deadline) {
        return None;
    }
    // Every equitable partition preserves each column's exact degree and exact
    // incident coefficient multiset. Partition columns first (including the
    // order-independent 128-bit multiset digest of column values) so asymmetric
    // dense models bail out in one linear scan before allocating `RowCsr`.
    let max_columns = model.num_col * 3 / 4;
    let columns = Partition::new(
        (0..model.num_col).map(|c| {
            let beg = model.a_start[c];
            let end = model.a_start[c + 1];
            let mut h1 = 0u64;
            let mut h2 = 0u64;
            for &v in &model.a_value[beg..end] {
                let bits = v.to_bits();
                h1 = h1.wrapping_add(splitmix64(bits));
                h2 ^= splitmix64(bits.rotate_left(17));
            }
            (
                end - beg,
                h1,
                h2,
                model.col_lb[c].to_bits(),
                model.col_ub[c].to_bits(),
                model.col_cost[c].to_bits(),
                model.col_is_int[c],
            )
        }),
        deadline,
    )?;
    if columns.count() > max_columns {
        return None;
    }

    let row_entries = RowCsr::from_model(model, deadline)?;
    let rows = Partition::new(
        (0..model.num_row).map(|r| {
            let beg = row_entries.start[r];
            let end = row_entries.start[r + 1];
            let mut h1 = 0u64;
            let mut h2 = 0u64;
            for &v in &row_entries.val[beg..end] {
                let bits = v.to_bits();
                h1 = h1.wrapping_add(splitmix64(bits));
                h2 ^= splitmix64(bits.rotate_left(17));
            }
            (
                end - beg,
                h1,
                h2,
                model.row_lb[r].to_bits(),
                model.row_ub[r].to_bits(),
            )
        }),
        deadline,
    )?;

    let (rows, columns) = refine(model, &row_entries, rows, columns, max_columns, deadline)?;
    build_folded_model(model, &row_entries, rows, columns, deadline)
}

#[derive(Clone, Copy)]
struct NodeSig {
    len: u32,
    uniform: bool,
    first: u64,
    hash1: u64,
    hash2: u64,
}

impl Default for NodeSig {
    #[inline]
    fn default() -> Self {
        Self {
            len: 0,
            uniform: true,
            first: 0,
            hash1: 0,
            hash2: 0,
        }
    }
}

fn refine(
    model: &LpModel,
    row_entries: &RowCsr,
    rows: Partition,
    columns: Partition,
    max_columns: usize,
    deadline: Option<Instant>,
) -> Option<(Partition, Partition)> {
    let num_nodes = model.num_row + model.num_col;
    let mut groups = vec![Vec::new(); rows.count() + columns.count()];
    let mut column_groups = columns.count();
    let mut color = rows.colors;
    color.extend(
        columns
            .colors
            .into_iter()
            .map(|c| c + groups.len() - column_groups),
    );
    let mut positions = vec![0; num_nodes];
    for (node, &group) in color.iter().enumerate() {
        positions[node] = groups[group].len();
        groups[group].push(node);
    }
    // Seed pending splitters smallest-first so asymmetric graphs fracture
    // cheaply without scanning giant splitters first.
    let mut initial_splitters: Vec<usize> = (0..groups.len()).collect();
    initial_splitters.sort_unstable_by_key(|&g| (groups[g].len(), g));
    let mut pending: VecDeque<usize> = initial_splitters.into();
    let mut queued = vec![true; groups.len()];
    // Uniform-value fast path packed into one cache-friendly `NodeSig` per node:
    // when all edges from a splitter into `node` carry the exact same coefficient
    // bit pattern (common on 0-1 / unit-coeff blocks), represent the multiset as
    // `(len, first)` with zero Vec pushes or sorting. Materialize `signatures[node]`
    // lazily only when a second distinct coefficient value arrives.
    let mut sigs = vec![NodeSig::default(); num_nodes];
    let mut signatures = vec![Vec::<u64>::new(); num_nodes];
    let mut touched = Vec::new();
    let mut touched_keys: Vec<(u32, u32, u64, u64, u32)> = Vec::new();
    let mut new_groups = Vec::new();
    // Generous Hopcroft refinement cap (`O(nnz * log V)`) for genuinely
    // symmetric models, with an earlier bailout once over half the columns have
    // already fractured into distinct classes.
    let nnz = model.a_value.len();
    let fractured_budget = nnz.saturating_mul(6).max(2_000_000);
    let max_work_budget = nnz.saturating_mul(32).max(8_000_000);
    let mut work = 0usize;

    while let Some(splitter) = pending.pop_front() {
        if expired(deadline) {
            return None;
        }
        queued[splitter] = false;
        let mut add_edge = |node: usize, value: f64| {
            // A singleton class can never split; skip all signature work.
            if groups[color[node]].len() <= 1 {
                return;
            }
            let bits = value.to_bits();
            let s = &mut sigs[node];
            let len = s.len;
            if len == 0 {
                touched.push(node);
                s.first = bits;
                s.uniform = true;
            } else if s.uniform && bits != s.first {
                s.uniform = false;
                let sig = &mut signatures[node];
                sig.reserve(len as usize + 1);
                sig.resize(len as usize, s.first);
                sig.push(bits);
            } else if !s.uniform {
                signatures[node].push(bits);
            }
            s.len = len + 1;
            s.hash1 = s.hash1.wrapping_add(splitmix64(bits));
            s.hash2 ^= splitmix64(bits.rotate_left(17));
        };
        let work_limit = if column_groups > model.num_col / 2 {
            fractured_budget
        } else {
            max_work_budget
        };
        for (i, &node) in groups[splitter].iter().enumerate() {
            if i % 256 == 0 && expired(deadline) {
                return None;
            }
            if node < model.num_row {
                let beg = row_entries.start[node];
                let end = row_entries.start[node + 1];
                work = work.saturating_add(end - beg);
                if work > work_limit {
                    return None;
                }
                for p in beg..end {
                    add_edge(
                        model.num_row + row_entries.col[p] as usize,
                        row_entries.val[p],
                    );
                }
            } else {
                let c = node - model.num_row;
                let beg = model.a_start[c];
                let end = model.a_start[c + 1];
                work = work.saturating_add(end - beg);
                if work > work_limit {
                    return None;
                }
                for k in beg..end {
                    add_edge(model.a_index[k], model.a_value[k]);
                }
            }
        }
        if touched.is_empty() {
            continue;
        }
        touched_keys.clear();
        touched_keys.reserve(touched.len());
        for &node in &touched {
            let s = sigs[node];
            touched_keys.push((color[node] as u32, s.len, s.hash1, s.hash2, node as u32));
        }
        touched_keys.sort_unstable();
        touched.clear();
        for &(_, _, _, _, node) in &touched_keys {
            touched.push(node as usize);
        }
        // Only sort non-uniform multiset signatures inside buckets with >1 node
        // sharing `(color, len, hash1, hash2)`, preserving exact multiset
        // equality even under a hypothetical 128-bit hash collision.
        let mut bstart = 0;
        while bstart < touched.len() {
            let k0 = touched_keys[bstart];
            let key0 = (k0.0, k0.1, k0.2, k0.3);
            let mut bend = bstart + 1;
            while bend < touched.len() {
                let kb = touched_keys[bend];
                if (kb.0, kb.1, kb.2, kb.3) != key0 {
                    break;
                }
                bend += 1;
            }
            let blen = bend - bstart;
            if blen > 1 {
                let bucket = &mut touched[bstart..bend];
                let mut any_non_uniform = false;
                for (i, &node) in bucket.iter().enumerate() {
                    if i % 256 == 0 && expired(deadline) {
                        return None;
                    }
                    if !sigs[node].uniform {
                        any_non_uniform = true;
                        work = work.saturating_add(signatures[node].len());
                        if work > work_limit {
                            return None;
                        }
                        signatures[node].sort_unstable();
                    }
                }
                if any_non_uniform {
                    // Materialize any uniform node in a mixed bucket (possible only
                    // under a 128-bit hash collision) so exact slice comparison works.
                    for &node in bucket.iter() {
                        if sigs[node].uniform {
                            sigs[node].uniform = false;
                            signatures[node].resize(sigs[node].len as usize, sigs[node].first);
                        }
                    }
                    let first_sig = &signatures[bucket[0]];
                    if bucket[1..]
                        .iter()
                        .any(|&node| &signatures[node] != first_sig)
                    {
                        bucket.sort_unstable_by(|&a, &b| signatures[a].cmp(&signatures[b]));
                    }
                } else {
                    let first_val = sigs[bucket[0]].first;
                    if bucket[1..]
                        .iter()
                        .any(|&node| sigs[node].first != first_val)
                    {
                        bucket.sort_unstable_by_key(|&node| sigs[node].first);
                    }
                }
            }
            bstart = bend;
        }

        let mut start = 0;
        while start < touched.len() {
            if expired(deadline) {
                return None;
            }
            let old = color[touched[start]];
            let len = touched[start..].partition_point(|&node| color[node] == old);
            let block = &touched[start..start + len];
            start += len;
            let mut parts = block.chunk_by(|&a, &b| {
                let (sa, sb) = (sigs[a], sigs[b]);
                if sa.len != sb.len || sa.hash1 != sb.hash1 || sa.hash2 != sb.hash2 {
                    return false;
                }
                if sa.uniform && sb.uniform {
                    sa.first == sb.first
                } else if !sa.uniform && !sb.uniform {
                    signatures[a] == signatures[b]
                } else {
                    false
                }
            });
            // Keep the untouched nodes in the old group. If every node was
            // touched, keep one of the signature groups there instead.
            if block.len() == groups[old].len() {
                parts.next();
            }
            new_groups.clear();
            for part in parts {
                let id = groups.len();
                for (position, &node) in part.iter().enumerate() {
                    let old_group = &mut groups[old];
                    old_group.swap_remove(positions[node]);
                    if let Some(&moved) = old_group.get(positions[node]) {
                        positions[moved] = positions[node];
                    }
                    positions[node] = position;
                    color[node] = id;
                }
                groups.push(part.to_vec());
                queued.push(false);
                new_groups.push(id);
            }
            if new_groups.is_empty() {
                continue;
            }
            if block[0] >= model.num_row {
                column_groups += new_groups.len();
                if column_groups > max_columns {
                    return None;
                }
            }

            // An already processed class equals the disjoint union of its
            // parts. Testing all but the largest part is enough to refine with
            // respect to every part, and bounds how often an edge is scanned.
            if !queued[old] {
                new_groups.push(old);
                let largest = new_groups
                    .iter()
                    .enumerate()
                    .max_by_key(|&(_, &group)| groups[group].len())
                    .unwrap()
                    .0;
                new_groups.swap_remove(largest);
            }
            for &group in &new_groups {
                queued[group] = true;
                pending.push_back(group);
            }
        }
        for node in touched.drain(..) {
            if !sigs[node].uniform {
                signatures[node].clear();
            }
            sigs[node] = NodeSig::default();
        }
    }

    Some((
        Partition::new(color[..model.num_row].iter().copied(), deadline)?,
        Partition::new(color[model.num_row..].iter().copied(), deadline)?,
    ))
}

fn build_folded_model(
    model: &LpModel,
    row_entries: &RowCsr,
    rows: Partition,
    columns: Partition,
    deadline: Option<Instant>,
) -> Option<FoldedModel> {
    let n_col_groups = columns.count();
    let mut folded_columns = vec![Vec::new(); n_col_groups];
    let mut counts = vec![0usize; rows.count()];
    for &group in &rows.colors {
        counts[group] += 1;
    }
    let mut row_lb = Vec::with_capacity(rows.count());
    let mut row_ub = Vec::with_capacity(rows.count());
    let mut dual_divisor = Vec::with_capacity(rows.count());
    let mut acc = vec![0.0f64; n_col_groups];
    let mut seen = vec![false; n_col_groups];
    let mut touched_groups = Vec::new();
    let mut row = Vec::new();
    for (folded_row, &r) in rows.representatives.iter().enumerate() {
        if folded_row % 256 == 0 && expired(deadline) {
            return None;
        }
        touched_groups.clear();
        row.clear();
        let beg = row_entries.start[r];
        let end = row_entries.start[r + 1];
        for p in beg..end {
            let group = columns.colors[row_entries.col[p] as usize];
            let coefficient = row_entries.val[p];
            if !seen[group] {
                seen[group] = true;
                touched_groups.push(group);
                acc[group] = coefficient;
            } else {
                let sum = acc[group];
                let next = sum + coefficient;
                let part = next - sum;
                let roundoff = (sum - (next - part)) + (coefficient - part);
                if !next.is_finite() || roundoff != 0.0 {
                    for &g in &touched_groups {
                        seen[g] = false;
                        acc[g] = 0.0;
                    }
                    return None;
                }
                acc[group] = next;
            }
        }
        for &g in &touched_groups {
            let sum = acc[g];
            seen[g] = false;
            acc[g] = 0.0;
            if sum != 0.0 {
                row.push((g, sum));
            }
        }
        // Scaling a representative row by |R|/2^k makes its original price
        // y/2^k. This avoids rounding y/|R| to the wrong side of a dual
        // inequality when |R| has an odd factor. Scale only exactly
        // representable coefficients and finite sides, preserving sentinels.
        let count = counts[folded_row];
        let power = count.next_power_of_two() as f64;
        let scale = count as f64 / power;
        let lb = model.row_lb[r];
        let ub = model.row_ub[r];
        let can_scale = scale == 1.0
            || (row.iter().all(|&(_, a)| exact_product(scale, a, scale * a))
                && [lb, ub]
                    .iter()
                    .all(|&v| v.abs() >= INF_THRESH || exact_product(scale, v, scale * v)));
        let (scale, divisor) = if can_scale {
            (scale, power)
        } else {
            (1.0, count as f64)
        };
        dual_divisor.push(divisor);
        row_lb.push(if lb.abs() < INF_THRESH {
            lb * scale
        } else {
            lb
        });
        row_ub.push(if ub.abs() < INF_THRESH {
            ub * scale
        } else {
            ub
        });
        for &(c, a) in &row {
            folded_columns[c].push((folded_row, a * scale));
        }
    }

    let mut multiplicity = vec![0_usize; columns.count()];
    for &group in &columns.colors {
        multiplicity[group] += 1;
    }
    let mut col_cost = Vec::with_capacity(columns.count());
    for (&c, count) in columns.representatives.iter().zip(multiplicity) {
        let cost = model.col_cost[c] * count as f64;
        if !cost.is_finite() || model.col_cost[c].mul_add(count as f64, -cost) != 0.0 {
            return None;
        }
        col_cost.push(cost);
    }

    let mut a_start = Vec::with_capacity(columns.count() + 1);
    let mut a_index = Vec::new();
    let mut a_value = Vec::new();
    a_start.push(0);
    for coefficients in folded_columns {
        for (row, value) in coefficients {
            a_index.push(row);
            a_value.push(value);
        }
        a_start.push(a_index.len());
    }

    Some(FoldedModel {
        model: LpModel {
            name: model.name.clone(),
            num_row: rows.count(),
            num_col: columns.count(),
            obj_offset: model.obj_offset,
            col_cost,
            col_lb: columns
                .representatives
                .iter()
                .map(|&c| model.col_lb[c])
                .collect(),
            col_ub: columns
                .representatives
                .iter()
                .map(|&c| model.col_ub[c])
                .collect(),
            col_is_int: columns
                .representatives
                .iter()
                .map(|&c| model.col_is_int[c])
                .collect(),
            row_lb,
            row_ub,
            a_start,
            a_index,
            a_value,
        },
        rows: FoldedRows {
            classes: rows.colors,
            dual_divisor,
        },
        column_classes: columns.colors,
    })
}
