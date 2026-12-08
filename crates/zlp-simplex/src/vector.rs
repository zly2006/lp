//! Compact hybrid sparse/dense vector for simplex operations.

pub const TINY: f64 = 1e-14;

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
