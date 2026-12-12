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

//! macOS hardware PMU backend via dynamically loaded `kperf` / `kperfdata` (`kpc` / `kpep`).
//!
//! Uses `dlopen` at runtime so builds never link private Apple frameworks.
//! Requires root privileges (`sudo`) for `kpc_force_all_ctrs_set` and
//! `kpc_set_config`; when run unprivileged, [`HwPmuGuard::start`] degrades
//! silently to an inactive guard returning `None`.

use super::HwPmuSnapshot;
use libc::{RTLD_LAZY, RTLD_LOCAL, c_char, c_int, c_void, dlopen, dlsym};
use std::ffi::CStr;
use std::ptr;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

/// Maximum number of hardware counters supported in a `kpc` buffer.
const MAX_COUNTERS: usize = 32;
/// `kpep_config_add_event` flag requesting user-space-only (EL0 / ring 3) counting.
const KPEP_FLAG_USER: u32 = 1;

/// Prevents concurrent guards in the same process from clobbering system `kpc` config.
static KPC_ACTIVE: AtomicBool = AtomicBool::new(false);

type KpcGetCounterCountFn = unsafe extern "C" fn(classes: u32) -> u32;
type KpcSetConfigFn = unsafe extern "C" fn(classes: u32, config: *mut u64) -> c_int;
type KpcSetCountingFn = unsafe extern "C" fn(classes: u32) -> c_int;
type KpcSetThreadCountingFn = unsafe extern "C" fn(classes: u32) -> c_int;
type KpcGetThreadCountersFn =
    unsafe extern "C" fn(tid: c_int, buf_count: u32, buf: *mut u64) -> c_int;
type KpcForceAllCtrsSetFn = unsafe extern "C" fn(val: c_int) -> c_int;

type KpepDbCreateFn = unsafe extern "C" fn(name: *const c_char, db: *mut *mut c_void) -> c_int;
type KpepDbFreeFn = unsafe extern "C" fn(db: *mut c_void);
type KpepDbEventFn =
    unsafe extern "C" fn(db: *mut c_void, name: *const c_char, ev: *mut *mut c_void) -> c_int;
type KpepConfigCreateFn = unsafe extern "C" fn(db: *mut c_void, cfg: *mut *mut c_void) -> c_int;
type KpepConfigFreeFn = unsafe extern "C" fn(cfg: *mut c_void);
type KpepConfigForceCountersFn = unsafe extern "C" fn(cfg: *mut c_void) -> c_int;
type KpepConfigAddEventFn =
    unsafe extern "C" fn(cfg: *mut c_void, ev: *mut *mut c_void, flag: u32, err: *mut u32) -> c_int;
type KpepConfigKpcClassesFn = unsafe extern "C" fn(cfg: *mut c_void, classes: *mut u32) -> c_int;
type KpepConfigKpcCountFn = unsafe extern "C" fn(cfg: *mut c_void, count: *mut usize) -> c_int;
type KpepConfigKpcMapFn =
    unsafe extern "C" fn(cfg: *mut c_void, buf: *mut usize, buf_size: usize) -> c_int;
type KpepConfigKpcFn =
    unsafe extern "C" fn(cfg: *mut c_void, buf: *mut u64, buf_size: usize) -> c_int;

/// Dynamically resolved `kperf` and `kperfdata` entry points.
struct KperfApi {
    kpc_get_counter_count: KpcGetCounterCountFn,
    kpc_set_config: KpcSetConfigFn,
    kpc_set_counting: KpcSetCountingFn,
    kpc_set_thread_counting: KpcSetThreadCountingFn,
    kpc_get_thread_counters: KpcGetThreadCountersFn,
    kpc_force_all_ctrs_set: KpcForceAllCtrsSetFn,
    kpep_db_create: KpepDbCreateFn,
    kpep_db_free: KpepDbFreeFn,
    kpep_db_event: KpepDbEventFn,
    kpep_config_create: KpepConfigCreateFn,
    kpep_config_free: KpepConfigFreeFn,
    kpep_config_force_counters: KpepConfigForceCountersFn,
    kpep_config_add_event: KpepConfigAddEventFn,
    kpep_config_kpc_classes: KpepConfigKpcClassesFn,
    kpep_config_kpc_count: KpepConfigKpcCountFn,
    kpep_config_kpc_map: KpepConfigKpcMapFn,
    kpep_config_kpc: KpepConfigKpcFn,
}

/// Resolve a symbol from an already-opened shared library handle.
unsafe fn load_sym<T: Copy>(handle: *mut c_void, name: &CStr) -> Option<T> {
    // SAFETY: `handle` is a valid `dlopen` handle and `name` is NUL-terminated.
    let ptr = unsafe { dlsym(handle, name.as_ptr()) };
    if ptr.is_null() {
        return None;
    }
    // SAFETY: Caller guarantees `T` matches the C function signature of `name`.
    Some(unsafe { std::mem::transmute_copy(&ptr) })
}

/// Load `kperf` and `kperfdata` frameworks once per process.
fn kperf_api() -> Option<&'static KperfApi> {
    static API: OnceLock<Option<KperfApi>> = OnceLock::new();
    API.get_or_init(|| {
        // SAFETY: Standard `dlopen` / `dlsym` on Apple system framework paths.
        unsafe {
            let kp = dlopen(
                c"/System/Library/PrivateFrameworks/kperf.framework/kperf".as_ptr(),
                RTLD_LAZY | RTLD_LOCAL,
            );
            let kd = dlopen(
                c"/System/Library/PrivateFrameworks/kperfdata.framework/kperfdata".as_ptr(),
                RTLD_LAZY | RTLD_LOCAL,
            );
            if kp.is_null() || kd.is_null() {
                return None;
            }
            Some(KperfApi {
                kpc_get_counter_count: load_sym(kp, c"kpc_get_counter_count")?,
                kpc_set_config: load_sym(kp, c"kpc_set_config")?,
                kpc_set_counting: load_sym(kp, c"kpc_set_counting")?,
                kpc_set_thread_counting: load_sym(kp, c"kpc_set_thread_counting")?,
                kpc_get_thread_counters: load_sym(kp, c"kpc_get_thread_counters")?,
                kpc_force_all_ctrs_set: load_sym(kp, c"kpc_force_all_ctrs_set")?,
                kpep_db_create: load_sym(kd, c"kpep_db_create")?,
                kpep_db_free: load_sym(kd, c"kpep_db_free")?,
                kpep_db_event: load_sym(kd, c"kpep_db_event")?,
                kpep_config_create: load_sym(kd, c"kpep_config_create")?,
                kpep_config_free: load_sym(kd, c"kpep_config_free")?,
                kpep_config_force_counters: load_sym(kd, c"kpep_config_force_counters")?,
                kpep_config_add_event: load_sym(kd, c"kpep_config_add_event")?,
                kpep_config_kpc_classes: load_sym(kd, c"kpep_config_kpc_classes")?,
                kpep_config_kpc_count: load_sym(kd, c"kpep_config_kpc_count")?,
                kpep_config_kpc_map: load_sym(kd, c"kpep_config_kpc_map")?,
                kpep_config_kpc: load_sym(kd, c"kpep_config_kpc")?,
            })
        }
    })
    .as_ref()
}

/// Slot indices within the `kpc_get_thread_counters` buffer for each metric.
#[derive(Clone, Copy, Debug, Default)]
struct CounterSlots {
    cycles: Option<usize>,
    instructions: Option<usize>,
    l1d_load_misses: Option<usize>,
    dtlb_load_misses: Option<usize>,
    branch_misses: Option<usize>,
}

/// Try adding the first supported event name from `candidates` into `cfg`.
///
/// Returns the sequential `kpep` event index (used to index `kpc_map`) if one succeeded.
unsafe fn add_first_event(
    api: &KperfApi,
    db: *mut c_void,
    cfg: *mut c_void,
    candidates: &[&CStr],
    next_event_idx: &mut usize,
) -> Option<usize> {
    for &name in candidates {
        let mut ev: *mut c_void = ptr::null_mut();
        // SAFETY: `db` and `cfg` are valid handles owned by the caller.
        let rc_db = unsafe { (api.kpep_db_event)(db, name.as_ptr(), &mut ev) };
        if rc_db != 0 || ev.is_null() {
            continue;
        }
        // SAFETY: `ev` was returned by `kpep_db_event` for this `db`.
        let rc_add =
            unsafe { (api.kpep_config_add_event)(cfg, &mut ev, KPEP_FLAG_USER, ptr::null_mut()) };
        if rc_add == 0 {
            let idx = *next_event_idx;
            *next_event_idx += 1;
            return Some(idx);
        }
    }
    None
}

/// Active macOS hardware PMU session state.
#[derive(Debug)]
struct ActiveKpc {
    counter_count: u32,
    slots: CounterSlots,
    start: [u64; MAX_COUNTERS],
}

/// RAII guard capturing thread-level hardware PMU counters on macOS via `kperf`.
///
/// Captures current-thread counters (`kpc_get_thread_counters(0, ...)`) when
/// executed with root privileges (`sudo`). When run unprivileged, degrades
/// cleanly to an inactive guard whose [`finish`](Self::finish) returns `None`.
#[derive(Debug)]
pub struct HwPmuGuard {
    active: Option<ActiveKpc>,
}

impl HwPmuGuard {
    /// Start thread-level hardware PMU counting on macOS if privileged and available.
    pub fn start() -> Self {
        let Some(api) = kperf_api() else {
            return Self { active: None };
        };
        if KPC_ACTIVE
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            return Self { active: None };
        }

        let active = Self::try_start(api);
        if active.is_none() {
            KPC_ACTIVE.store(false, Ordering::Release);
        }
        Self { active }
    }

    fn try_start(api: &KperfApi) -> Option<ActiveKpc> {
        let mut db: *mut c_void = ptr::null_mut();
        let mut cfg: *mut c_void = ptr::null_mut();

        // SAFETY: All `kpep`/`kpc` pointers are valid stack storage or handles checked for non-null.
        unsafe {
            if (api.kpep_db_create)(ptr::null(), &mut db) != 0 || db.is_null() {
                return None;
            }
            let result = (|| -> Option<ActiveKpc> {
                if (api.kpep_config_create)(db, &mut cfg) != 0 || cfg.is_null() {
                    return None;
                }
                if (api.kpep_config_force_counters)(cfg) != 0 {
                    return None;
                }

                let mut next_idx = 0usize;
                let idx_cycles = add_first_event(
                    api,
                    db,
                    cfg,
                    &[
                        c"FIXED_CYCLES",
                        c"CPU_CLK_UNHALTED.THREAD",
                        c"CPU_CLK_UNHALTED.CORE",
                    ],
                    &mut next_idx,
                );
                let idx_insns = add_first_event(
                    api,
                    db,
                    cfg,
                    &[c"FIXED_INSTRUCTIONS", c"INST_RETIRED.ANY"],
                    &mut next_idx,
                );
                let idx_l1d = add_first_event(
                    api,
                    db,
                    cfg,
                    &[
                        c"L1D_CACHE_MISS_LD_NONSPEC",
                        c"L1D_CACHE_MISS_LD",
                        c"L1D.REPLACEMENT",
                    ],
                    &mut next_idx,
                );
                let idx_dtlb = add_first_event(
                    api,
                    db,
                    cfg,
                    &[
                        c"L2_TLB_MISS_DATA",
                        c"L1D_TLB_MISS_NONSPEC",
                        c"L1D_TLB_MISS",
                        c"DTLB_LOAD_MISSES.MISS_CAUSES_A_WALK",
                    ],
                    &mut next_idx,
                );
                let idx_br = add_first_event(
                    api,
                    db,
                    cfg,
                    &[c"BRANCH_MISPRED_NONSPEC", c"BR_MISP_RETIRED.ALL_BRANCHES"],
                    &mut next_idx,
                );
                if next_idx == 0 {
                    return None;
                }

                let mut classes = 0u32;
                let mut reg_count = 0usize;
                let mut kpc_map = [0usize; MAX_COUNTERS];
                let mut kpc_regs = [0u64; MAX_COUNTERS];
                if (api.kpep_config_kpc_classes)(cfg, &mut classes) != 0
                    || (api.kpep_config_kpc_count)(cfg, &mut reg_count) != 0
                    || reg_count > MAX_COUNTERS
                    || (api.kpep_config_kpc_map)(
                        cfg,
                        kpc_map.as_mut_ptr(),
                        std::mem::size_of_val(&kpc_map),
                    ) != 0
                    || (api.kpep_config_kpc)(
                        cfg,
                        kpc_regs.as_mut_ptr(),
                        std::mem::size_of_val(&kpc_regs),
                    ) != 0
                {
                    return None;
                }

                // Privilege-gated kernel calls: fail cleanly with EACCES when non-root.
                // Must call `kpc_force_all_ctrs_set(1)` BEFORE querying
                // `kpc_get_counter_count(classes)`, because forcing all counters expands
                // `KPC_CLASS_FIXED_MASK | KPC_CLASS_CONFIGURABLE_MASK` on Apple Silicon
                // from 8 (2 fixed + 6 config) to 10 (2 fixed + 8 config).
                if (api.kpc_force_all_ctrs_set)(1) != 0 {
                    return None;
                }
                let counter_count = (api.kpc_get_counter_count)(classes);
                if counter_count == 0
                    || (counter_count as usize) > MAX_COUNTERS
                    || (api.kpc_set_config)(classes, kpc_regs.as_mut_ptr()) != 0
                    || (api.kpc_set_counting)(classes) != 0
                    || (api.kpc_set_thread_counting)(classes) != 0
                {
                    (api.kpc_set_thread_counting)(0);
                    (api.kpc_set_counting)(0);
                    (api.kpc_force_all_ctrs_set)(0);
                    return None;
                }

                let mut start = [0u64; MAX_COUNTERS];
                if (api.kpc_get_thread_counters)(0, counter_count, start.as_mut_ptr()) != 0 {
                    (api.kpc_set_thread_counting)(0);
                    (api.kpc_set_counting)(0);
                    (api.kpc_force_all_ctrs_set)(0);
                    return None;
                }

                let map_slot = |idx: Option<usize>| -> Option<usize> {
                    let slot = kpc_map[idx?];
                    (slot < counter_count as usize).then_some(slot)
                };

                Some(ActiveKpc {
                    counter_count,
                    slots: CounterSlots {
                        cycles: map_slot(idx_cycles),
                        instructions: map_slot(idx_insns),
                        l1d_load_misses: map_slot(idx_l1d),
                        dtlb_load_misses: map_slot(idx_dtlb),
                        branch_misses: map_slot(idx_br),
                    },
                    start,
                })
            })();

            if !cfg.is_null() {
                (api.kpep_config_free)(cfg);
            }
            (api.kpep_db_free)(db);
            result
        }
    }

    /// Read thread hardware counters, stop `kpc` counting, and return counter deltas.
    pub fn finish(mut self) -> Option<HwPmuSnapshot> {
        let state = self.active.take()?;
        let api = kperf_api();
        let mut end = [0u64; MAX_COUNTERS];
        let read_ok = api.is_some_and(|api| {
            // SAFETY: `state.counter_count <= MAX_COUNTERS` was checked at start.
            let rc =
                unsafe { (api.kpc_get_thread_counters)(0, state.counter_count, end.as_mut_ptr()) };
            // Always clean up hardware counter ownership immediately after reading.
            unsafe {
                (api.kpc_set_thread_counting)(0);
                (api.kpc_set_counting)(0);
                (api.kpc_force_all_ctrs_set)(0);
            }
            rc == 0
        });
        KPC_ACTIVE.store(false, Ordering::Release);

        if !read_ok {
            return None;
        }
        let delta = |slot: Option<usize>| -> Option<u64> {
            let s = slot?;
            Some(end[s].saturating_sub(state.start[s]))
        };
        let snap = HwPmuSnapshot {
            instructions: delta(state.slots.instructions),
            cycles: delta(state.slots.cycles),
            l1d_load_misses: delta(state.slots.l1d_load_misses),
            llc_load_misses: None,
            dtlb_load_misses: delta(state.slots.dtlb_load_misses),
            branch_misses: delta(state.slots.branch_misses),
        };
        if snap.is_empty() { None } else { Some(snap) }
    }
}

impl Drop for HwPmuGuard {
    fn drop(&mut self) {
        if self.active.take().is_some() {
            if let Some(api) = kperf_api() {
                // SAFETY: Releases process-wide `kpc` counting if guard is dropped without `finish`.
                unsafe {
                    (api.kpc_set_thread_counting)(0);
                    (api.kpc_set_counting)(0);
                    (api.kpc_force_all_ctrs_set)(0);
                }
            }
            KPC_ACTIVE.store(false, Ordering::Release);
        }
    }
}
