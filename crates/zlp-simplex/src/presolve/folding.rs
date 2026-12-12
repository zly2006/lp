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
    let nnz = model.a_value.len();
    // Skip equitable folding on large dense matrices where refinement
    // pushes and sorts millions of dense edge signatures before failing.
    if nnz > 500_000 {
        let avg_row_deg = nnz / model.num_row.max(1);
        let avg_col_deg = nnz / model.num_col.max(1);
        if model.num_row < 2000 || avg_row_deg > 128 || avg_col_deg > 128 {
            return None;
        }
    }
    // Partition columns first (including exact column degree, which every
    // equitable partition preserves) so non-symmetric models bail out before
    // partitioning rows or constructing RowCsr.
    let max_columns = model.num_col * 3 / 4;
    let columns = Partition::new(
        (0..model.num_col).map(|c| {
            (
                model.a_start[c + 1] - model.a_start[c],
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
    let rows = Partition::new(
        model
            .row_lb
            .iter()
            .zip(&model.row_ub)
            .map(|(&lb, &ub)| (lb.to_bits(), ub.to_bits())),
        deadline,
    )?;

    let row_entries = RowCsr::from_model(model, deadline)?;

    let (rows, columns) = refine(model, &row_entries, rows, columns, max_columns, deadline)?;
    build_folded_model(model, &row_entries, rows, columns, deadline)
}

fn refine(
    model: &LpModel,
    row_entries: &RowCsr,
    rows: Partition,
    columns: Partition,
    max_columns: usize,
    deadline: Option<Instant>,
) -> Option<(Partition, Partition)> {
    let mut groups = vec![Vec::new(); rows.count() + columns.count()];
    let mut column_groups = columns.count();
    let mut color = rows.colors;
    color.extend(
        columns
            .colors
            .into_iter()
            .map(|c| c + groups.len() - column_groups),
    );
    let mut positions = vec![0; color.len()];
    for (node, &group) in color.iter().enumerate() {
        positions[node] = groups[group].len();
        groups[group].push(node);
    }
    let mut pending: VecDeque<usize> = (0..groups.len()).collect();
    let mut queued = vec![true; groups.len()];
    let mut signatures = vec![Vec::<u64>::new(); color.len()];
    let mut sig_hash1 = vec![0u64; color.len()];
    let mut sig_hash2 = vec![0u64; color.len()];
    let mut touched = Vec::new();
    let mut new_groups = Vec::new();
    // Deterministic linear work cap so non-foldable large graphs abort early
    // instead of spending O(nnz log n) sorting multiset signatures.
    let work_budget = model.a_value.len().saturating_mul(8).max(2_000_000);
    let mut work = 0usize;

    while let Some(splitter) = pending.pop_front() {
        if expired(deadline) {
            return None;
        }
        queued[splitter] = false;
        let mut add_edge = |node: usize, value: f64| {
            let bits = value.to_bits();
            if signatures[node].is_empty() {
                touched.push(node);
            }
            signatures[node].push(bits);
            sig_hash1[node] = sig_hash1[node].wrapping_add(splitmix64(bits));
            sig_hash2[node] ^= splitmix64(bits.rotate_left(17));
        };
        for (i, &node) in groups[splitter].iter().enumerate() {
            if i % 256 == 0 && expired(deadline) {
                return None;
            }
            if node < model.num_row {
                let beg = row_entries.start[node];
                let end = row_entries.start[node + 1];
                work = work.saturating_add(end - beg);
                if work > work_budget {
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
                if work > work_budget {
                    return None;
                }
                for k in beg..end {
                    add_edge(model.a_index[k], model.a_value[k]);
                }
            }
        }
        touched.sort_unstable_by_key(|&node| {
            (
                color[node],
                signatures[node].len(),
                sig_hash1[node],
                sig_hash2[node],
            )
        });
        // Only sort multiset signatures inside buckets with >1 node that share
        // (color, len, hash1, hash2), preserving exact multiset equality even
        // under a hypothetical 128-bit hash collision.
        let mut bstart = 0;
        while bstart < touched.len() {
            let n0 = touched[bstart];
            let key0 = (
                color[n0],
                signatures[n0].len(),
                sig_hash1[n0],
                sig_hash2[n0],
            );
            let blen = touched[bstart..].partition_point(|&node| {
                (
                    color[node],
                    signatures[node].len(),
                    sig_hash1[node],
                    sig_hash2[node],
                ) == key0
            });
            if blen > 1 {
                let bucket = &mut touched[bstart..bstart + blen];
                for (i, &node) in bucket.iter().enumerate() {
                    if i % 256 == 0 && expired(deadline) {
                        return None;
                    }
                    work = work.saturating_add(signatures[node].len());
                    if work > work_budget {
                        return None;
                    }
                    signatures[node].sort_unstable();
                }
                // Check if any hash collision occurred inside the bucket.
                let first_sig = &signatures[bucket[0]];
                if bucket[1..]
                    .iter()
                    .any(|&node| &signatures[node] != first_sig)
                {
                    bucket.sort_unstable_by(|&a, &b| signatures[a].cmp(&signatures[b]));
                }
            }
            bstart += blen;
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
                signatures[a].len() == signatures[b].len()
                    && sig_hash1[a] == sig_hash1[b]
                    && sig_hash2[a] == sig_hash2[b]
                    && signatures[a] == signatures[b]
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
            signatures[node].clear();
            sig_hash1[node] = 0;
            sig_hash2[node] = 0;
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
    let mut folded_columns = vec![Vec::new(); columns.count()];
    let mut counts = vec![0usize; rows.count()];
    for &group in &rows.colors {
        counts[group] += 1;
    }
    let mut row_lb = Vec::with_capacity(rows.count());
    let mut row_ub = Vec::with_capacity(rows.count());
    let mut dual_divisor = Vec::with_capacity(rows.count());
    let mut entries = Vec::new();
    let mut row = Vec::new();
    for (folded_row, &r) in rows.representatives.iter().enumerate() {
        if folded_row % 256 == 0 && expired(deadline) {
            return None;
        }
        entries.clear();
        row.clear();
        let beg = row_entries.start[r];
        let end = row_entries.start[r + 1];
        for p in beg..end {
            entries.push((
                columns.colors[row_entries.col[p] as usize],
                row_entries.val[p],
            ));
        }
        entries.sort_unstable_by_key(|&(group, _)| group);
        for cluster in entries.chunk_by(|a, b| a.0 == b.0) {
            let mut sum = 0.0;
            for &(_, coefficient) in cluster {
                let next = sum + coefficient;
                let part = next - sum;
                let roundoff = (sum - (next - part)) + (coefficient - part);
                if !next.is_finite() || roundoff != 0.0 {
                    return None;
                }
                sum = next;
            }
            if sum != 0.0 {
                row.push((cluster[0].0, sum));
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
