/* GPAP — GPU-parallel (partial) assignment propagation: the C ABI of the engine core.
 *
 * BCP over K independent assumption sets at once, with no clause scanning: negated occurrence
 * lists (CSR) plus one packed word per (row, long clause) — low SHIFT bits count the
 * non-falsified literals, high bits hold the modular sum of the surviving literal indices, so
 * at count 1 the field is the forced literal (docs/ENGINE.md). Two entry points: (1) batched
 * assumption checking, gpap_engine_reset + gpap_engine_apply; (2) fused trajectory sampling,
 * gpap_engine_reset + gpap_engine_trajectory. Built on (1): gpap_check_sets, gpap_probe_* and
 * gpap_vivify. gpap_engine_update_clauses changes the formula in place.
 *
 * The library owns every device allocation and links no GPU library: it opens libcuda, or the
 * OpenCL library under $GPAP_BACKEND=opencl (part of the engine: see gpap_backend below), at
 * run time. An engine is not thread-safe (one per thread); on CUDA, calls run on the legacy
 * default stream of the device's primary context, so they interoperate with any CUDA runtime
 * user in the process.
 * Every call returns gpap_status; gpap_last_error() gives a thread-local message. */
#ifndef GPAP_H
#define GPAP_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    GPAP_OK = 0,
    GPAP_ERR_ARG = 1,       /* bad argument */
    GPAP_ERR_CUDA = 2,      /* a GPU driver call failed, on either backend (gpap_last_error) */
    GPAP_ERR_ENVELOPE = 3,  /* a pinned packed word, or the engine's, cannot hold a clause */
    GPAP_ERR_IO = 4,        /* file could not be read / parsed */
    GPAP_ERR_KERNEL = 5,    /* the backend has no kernel for the requested specialization */
    GPAP_ERR_MEMORY = 6     /* an allocation failed — device OR host; the message says which */
} gpap_status;

typedef enum {
    /* Let the engine choose per reset(K) with gpap_dispatch_wave. Input only: gpap_engine_mode
     * reports the resolved kernel. Zero on purpose, so `{0}` and NULL options both dispatch. */
    GPAP_MODE_AUTO = 0,
    GPAP_MODE_SCALAR = 1,   /* serial-trail propagate (best below ~2k clauses) */
    GPAP_MODE_WAVE = 2      /* warp-wide wavefront propagate (best above it) */
} gpap_mode;

typedef struct gpap_formula gpap_formula;
typedef struct gpap_engine gpap_engine;
typedef struct gpap_sampler gpap_sampler;

/* ------------------------------------------------------------------ formula */

typedef struct {
    int32_t num_vars;
    int32_t num_clauses;      /* empty clauses excluded (see has_empty_clause) */
    int32_t max_clause_len;
    int32_t shift;            /* the packed word's layout (gpap_packed_shift) */
    int32_t has_empty_clause; /* 1 => formula is trivially UNSAT */
    int64_t total_lits;
    /* num_clauses = units + num_bin + num_long; only LONG (length >= 3) clauses carry a packed
     * word and per-row state — length 2 are occ implication edges, length 1 live in the flush. */
    int32_t num_bin;          /* length-2 clauses */
    int32_t num_long;         /* length >= 3 clauses (the packed-word list) */
} gpap_formula_info;

/* Literal convention on this ABI: DIMACS signed literals (+v / -v, 1-based). The 2N internal
 * index scheme (+v -> 2(v-1), -v -> 2(v-1)+1) is used only where explicitly documented.
 * A clause is the SET of its literals: one written twice is kept once, so (x | x | y) builds as
 * (x | y) and (x | x) as the unit x, and every size, count and read-back below describes the
 * distinct literals. Clause count and order are unchanged; a tautology keeps both x and ~x. */
gpap_status gpap_formula_from_dimacs(const char *path, gpap_formula **out);
gpap_status gpap_formula_from_clauses(int32_t num_vars, const int32_t *flat_lits,
                                      const int32_t *clause_lens, int32_t num_clauses,
                                      gpap_formula **out);
void gpap_formula_info_get(const gpap_formula *f, gpap_formula_info *out);
void gpap_formula_free(gpap_formula *f);

/* Sign bit set on BINARY occurrence payloads, so a reader classifies an entry from the value it
 * already loaded. Unambiguous by construction: a long payload is a clause index <= INT32_MAX
 * (enforced at build), a binary payload a 2N index, below 2^31. Mask with ~GPAP_OCC_BIN_TAG. */
#define GPAP_OCC_BIN_TAG ((int32_t)0x80000000)

/* Read-back of the built structures; NULL out pointers query sizes. Entries of occ[l] below
 * mid_out[l] are BINARY (payload = the other literal's 2N index | GPAP_OCC_BIN_TAG), the rest
 * LONG (payload = index in 0..num_long-1). Units have no entry. mid_out has n_offsets - 1 entries. */
gpap_status gpap_formula_occ(const gpap_formula *f, int32_t *offsets_out, int32_t *mid_out,
                             int32_t *clauses_out, int32_t *n_offsets, int64_t *n_clauses);
gpap_status gpap_formula_clause_arrays(const gpap_formula *f, int32_t *sizes_out,
                                       int32_t *lit_sum_out);

/* The clauses as FLAT DIMACS literals (clause c = the next clause_sizes[c] entries, sizes from
 * gpap_formula_clause_arrays) in the original clause order; within a clause, ascending by
 * variable. `n_lits` (may be NULL) receives total_lits; lits_out NULL = query only. */
gpap_status gpap_formula_clauses(const gpap_formula *f, int32_t *lits_out, int64_t *n_lits);

/* Independent support from `c ind <v> ... 0` header lines (`cr <v> ...` accepted too), as
 * 0-based variable indices, ascending. out=NULL queries the count; 0 = none declared. */
gpap_status gpap_formula_support(const gpap_formula *f, int32_t *out, int32_t *count);

/* The packed word's layout for a formula shape, without building it: the count field's bits.
 * 1..30 is an int32 word, whose other bits hold the sum of literal indices; 32 is an int64
 * word split 32|32, which costs twice the bytes (gpap_row_bytes). THE rule
 * (cpp/src/formula.cpp): the sum field as wide as the value 2N needs and the count field the
 * rest, so the split follows from the variable count alone and adding clauses never moves it;
 * the int64 word where the longest clause does not fit the count field that leaves. Every
 * formula the builder takes has a layout. */
int32_t gpap_packed_shift(int32_t num_vars, int32_t max_clause_len);

/* ------------------------------------------------------------------ engine */

/* Engine options. NULL and `{0}` are the same struct and both mean every default (device 0,
 * auto kernel, the formula's packed layout): each field's zero is its default. */
typedef struct {
    int device;             /* device ordinal (0): CUDA's, or the OpenCL list (see gpap_backend) */
    gpap_mode mode;         /* GPAP_MODE_AUTO (0) = pick per reset(K); pin a kernel only to A/B */
    int32_t force_shift;    /* 0 = the formula's layout (gpap_packed_shift). To A/B or test:
                             * 1..30 pins an int32 split, GPAP_ERR_ENVELOPE where it does not
                             * hold the formula; 32 pins the int64 word, which always does.
                             * $GPAP_SHIFT is the same pin for every engine that sets none */
    int32_t vscan;          /* wave-kernel decision scan: 0 = default (on), 1 = on, -1 = off */
} gpap_engine_options;

gpap_status gpap_engine_create(const gpap_formula *f, const gpap_engine_options *opts,
                               gpap_engine **out);
void gpap_engine_free(gpap_engine *e);
/* Pin a kernel, or pass GPAP_MODE_AUTO to hand the choice back to gpap_engine_reset. */
gpap_status gpap_engine_set_mode(gpap_engine *e, gpap_mode mode);
/* The RESOLVED kernel (never GPAP_MODE_AUTO) -- what the next launch will actually run. */
gpap_mode gpap_engine_mode(const gpap_engine *e);
/* 1 while the engine still chooses its kernel per reset(K) — nothing pinned one (options,
 * gpap_engine_set_mode, or $GPAP_KERNEL). Ask this before pinning a kernel of your own. */
int32_t gpap_engine_auto(const gpap_engine *e);
int32_t gpap_engine_shift(const gpap_engine *e);
int32_t gpap_engine_k(const gpap_engine *e);
int32_t gpap_engine_num_vars(const gpap_engine *e);
int32_t gpap_engine_num_clauses(const gpap_engine *e);   /* TOTAL clauses (unit + bin + long) */
int32_t gpap_engine_num_long(const gpap_engine *e);      /* packed-word clauses: the row width */

/* What set an engine's last batch: the bound its sizing hit (docs/ENGINE.md §7). */
typedef enum {
    GPAP_BOUND_NONE = 0,    /* not sized yet */
    GPAP_BOUND_CAP = 1,     /* the batch cap: more memory would not raise the batch */
    GPAP_BOUND_MEMORY = 2,  /* the default memory rule: free memory less the reserve */
    GPAP_BOUND_LIMIT = 3,   /* the memory limit (gpap_set_mem_limit, GPAP_MEM_LIMIT) */
    GPAP_BOUND_GRANT = 4,   /* what a host's own plug grants */
    GPAP_BOUND_BUFFER = 5,  /* the device's one-buffer limit */
    GPAP_BOUND_WORK = 6,    /* the call had fewer sets than the batch has rows */
    GPAP_BOUND_USEFUL = 7,  /* the rows the device runs at once (the job queue) */
    GPAP_BOUND_PIN = 8      /* the caller pinned the batch (a chunk, a probe batch, set_k) */
} gpap_bound;
gpap_bound gpap_engine_batch_bound(const gpap_engine *e);
/* Device bytes this engine holds now, by kind: FORMULA is what it keeps through a trim (the
 * formula, its flush cache, pair masks, counters), ROWS what grows with a batch or a call. */
typedef enum { GPAP_MEM_ALL = 0, GPAP_MEM_FORMULA = 1, GPAP_MEM_ROWS = 2 } gpap_mem_kind;
int64_t gpap_engine_mem_held(const gpap_engine *e, gpap_mem_kind kind);
/* Give an idle engine's rows back and keep its formula: afterwards it holds 0 ROWS bytes and
 * the FORMULA bytes it held before, and K reads 0 until a reset takes rows again (every check,
 * probe sweep and sampling chunk resets first). For a second engine on the same device to size
 * as if this one held no rows: a live sampler while mining runs. An idle engine otherwise keeps
 * its rows, under a memory limit up to those of its biggest call while no other engine of GPAP's
 * own holds memory on the device: trim it before creating another. GPAP_ERR_ARG during a queued
 * call. A refused reset leaves an engine in the same state. */
gpap_status gpap_engine_trim(gpap_engine *e);

/* Add `n` clauses (DIMACS literals, `flat_lits` the n clauses back to back, `clause_lens` their
 * lengths; flat_lits may be NULL when every clause is empty) to the engine's formula, in place of
 * building a new engine: the engine then answers as a new engine on its clauses and these would,
 * with every literal its baseline had fixed still assumed (units given to gpap_assume_units, and
 * what clauses removed since had implied). Each clause is taken as the formula's own were (a unit
 * is a clause, a repeated literal counts once, an empty clause makes the formula unsat). Old
 * clauses keep their ids (gpap_engine_clause_ids), and the new ones follow; read the counts back
 * from gpap_engine_num_clauses and gpap_engine_num_long. The rows go (a long clause widens every
 * row): afterwards K is 1, as after create, and the next call fills its rows again. A sampler
 * created on the engine before the add refuses to run or to take a batch (gpap_sampler_set_k).
 * COST: the call uploads the change, not the formula. The device makes the new formula beside the
 * old one, from it, so for the call it holds both, and under 80 bytes for each literal that comes
 * or goes. (On a host plug without the kernels for it, or where the change's own upload does not
 * fit, the host builds the whole formula again and uploads it.) On a large formula the refilled
 * rows can cost more than the call: add clauses in batches, not one call per launch. n == 0 does
 * nothing. Refused with nothing changed: GPAP_ERR_ARG for a bad literal or length, or during a
 * queued call; GPAP_ERR_ENVELOPE for a clause longer than the
 * engine's packed word counts (the word was fixed at create, by the formula or a pin, and an add
 * never moves it: an engine on the int64 word takes any length). Failed later (GPAP_ERR_MEMORY
 * when the new formula does not fit beside the old one, under a limit or, where free memory is
 * measured, outside the memory reserve; or a device error): the engine keeps its old formula, and
 * its rows may be gone, as after gpap_engine_trim. A sampler made after an add takes the engine's
 * kernel as it finds it: where an earlier sampler pinned one for the old formula, call
 * gpap_engine_set_mode(e, GPAP_MODE_AUTO) first. */
gpap_status gpap_engine_add_clauses(gpap_engine *e, const int32_t *flat_lits,
                                    const int32_t *clause_lens, int32_t n);

/* Every clause of an engine's formula has an id, which never changes and is never given to another
 * clause. A clause of the formula the engine was created from has its position there (from 0,
 * empty clauses not counted); each clause added later takes the next id, in the order given (an
 * empty one takes none). So until a clause is removed, an id is the clause's position. `ids_out`
 * gets the ids of the clauses the engine has now (gpap_engine_num_clauses of them), ascending,
 * which is their order in every per-clause readout: gpap_sat_rows and gpap_check_sets have a
 * column for each, gpap_packed_rows one for each of 3 or more literals. `next_out` gets the id the
 * next added clause will take. Either may be NULL. */
gpap_status gpap_engine_clause_ids(const gpap_engine *e, int64_t *ids_out, int64_t *next_out);

/* Remove the `n_remove` clauses whose ids are in `remove`, in any order, and add `n_add` clauses
 * as gpap_engine_add_clauses takes them, in one step and at its cost; either count may be 0. (The
 * first call that removes a clause of 3 or more literals the engine was created with also writes
 * out the literals of all of those on the host: one pass over its lists, once an engine.)
 * The engine then answers as a new engine on the clauses that stay and the new ones would, with
 * every literal its baseline had fixed (its units, those given to gpap_assume_units, and what they
 * imply) still assumed; so an unsat formula stays unsat. To replace a clause by a shorter one,
 * remove its id and add the shorter. Without a removed clause the engine can find less, but what
 * it finds (a conflict, a failed literal, a literal gpap_vivify takes off) still follows from the
 * formula that had it. A sampler is the exception: its models satisfy the clauses that stay, so
 * they can violate a removed one that these do not imply. The rows, samplers created before, the
 * refusals and the failures are as for gpap_engine_add_clauses; GPAP_ERR_ARG also for an id no
 * clause has, or one listed twice. */
gpap_status gpap_engine_update_clauses(gpap_engine *e, const int64_t *remove, int32_t n_remove,
                                       const int32_t *flat_lits, const int32_t *clause_lens,
                                       int32_t n_add);

/* The GPU backend. The engine reaches the device through one interface (gpap/gpu_api.hpp) with
 * a plug per GPU library: "cuda" (the reference and the fast path, and the default but in a build
 * with GPAP_WITH_CUDA=OFF, which has "opencl" only) and "opencl" (the fixpoint kernels and the
 * support kernels in OpenCL C: no trajectory, so no sampling, and no `_dev` pointers —
 * docs/OPENCL.md). $GPAP_BACKEND chooses when an engine is created, so one process can hold
 * engines on both. Under "opencl" the `device` option indexes the OpenCL devices, GPUs first. */
const char *gpap_backend(void);    /* what a new engine would get; NULL (and an error) if
                                    * $GPAP_BACKEND names no backend */
const char *gpap_engine_backend(const gpap_engine *e);   /* or a host plug's own name
                                                         * (gpap::engine_create_on) */
const char *gpap_engine_device_name(const gpap_engine *e);
/* How many devices there are, and what each one is. Neither call needs an engine; both ask the
 * backend that $GPAP_BACKEND chooses at the time of the call.
 * gpap_device_count: the number of devices. A `device` option takes 0 up to this number minus
 * one. When it returns 0, gpap_last_error says why, for example a missing driver library. */
int32_t gpap_device_count(void);
typedef struct {            /* a field the backend cannot report is 0 */
    char    name[256];      /* as gpap_engine_device_name gives it; on opencl, with the OpenCL
                             * version */
    int64_t total_bytes;    /* memory size */
    int64_t free_bytes;     /* memory free now; 0 on opencl, which cannot tell */
    int32_t compute_units;  /* SMs on cuda, compute units on opencl */
    int32_t cc_major;       /* compute capability on cuda; 0 on opencl */
    int32_t cc_minor;
} gpap_device_info;
/* gpap_device_info_get: fills `out` for one device. Returns GPAP_ERR_ARG if `device` is not
 * below the count, or the backend's own error if it cannot open the device. Reading free memory
 * creates the device's context when no engine holds it, as gpap_mem_available does. */
gpap_status gpap_device_info_get(int device, gpap_device_info *out);
/* Ticks a second of the device clock this engine's queued launches read to stop at a deadline
 * (docs/ENGINE.md §6b): 1e9 where the device has one, on CUDA and NVIDIA's OpenCL driver, whose
 * `%globaltimer` counts nanoseconds; 0 where it has none: any other OpenCL device (gpap uses a
 * clock only where its rate is stated), bcp.cl built without one under $GPAP_QUEUE_CLOCK=0, or a
 * clock that fails the check. With 0, a call with a time budget, or on a device whose watchdog
 * kills long kernels, keeps its launches short instead. Checked once per backend, device and
 * process, when the first engine opens the device. $GPAP_QUEUE_CLOCK=0 also makes every call
 * ignore a clock it reports. */
double gpap_engine_clock_hz(const gpap_engine *e);

/* Restore K rows to the cached post-units-flush state (allocations reused when K matches), and
 * resolve GPAP_MODE_AUTO for this K — every entry point resets, so every entry point dispatches. */
gpap_status gpap_engine_reset(gpap_engine *e, int32_t K);

/* Entry point 1 — apply a (K, L) int32 matrix of INTERNAL literal indices (-1 = padding) and
 * BCP to fixpoint in one launch. Duplicates are skipped; l/~l pairs conflict the row. Reset first:
 * a queued call leaves its rows at the baseline too, but under a memory limit it may hold a
 * bigger call's rows where this matrix would go, and the apply is then refused.
 * PRECONDITION, unchecked and the caller's: every entry is -1 or in [0, 2N). An index past the
 * row's bitmap writes into a LATER row's assignment, the call returns GPAP_OK, and no readout
 * can tell. gpap_check_sets and gpap_probe_* validate before any launch — prefer them.
 * The `_dev` variants take a DEVICE pointer to the same int32 data, typed so that a caller's
 * int64 matrix fails to compile in C++ (in C it is a warning, an error from GCC 14 on); 16-byte
 * aligned (the AOT cubins carry a tt.divisibility(16) attribute on it), which cuMemAlloc and
 * framework allocators satisfy and a view may not. */
gpap_status gpap_engine_apply(gpap_engine *e, const int32_t *decisions_host, int32_t L);
gpap_status gpap_engine_apply_dev(gpap_engine *e, const int32_t *decisions_dev, int32_t L);

/* CLEAN-mode apply: the same fixpoint launch — identical conflict flags and (K,) counters —
 * that also restores its own packed rows to the post-flush baseline on exit, so the next reset
 * skips the K*M broadcast ("reset-lite", docs/findings/CLEAN_MODE_FINDINGS.md). reset() first.
 * Only the PACKED words are restored: flags + counters stay valid and bitmap readouts
 * (gpap_assignment_rows, gpap_var_bits, gpap_select_complete) see the fixpoint, but packed
 * readouts (gpap_sat_rows, gpap_check_sound), gpap_engine_recache_flush and any further launch
 * are REFUSED — they would run against the baseline (gpap_packed_rows alone is not refused: the
 * CLEAN identity gate reads it). GPAP_CLEAN=0 in the environment (read at create) makes this a
 * plain apply and every reset a broadcast. */
gpap_status gpap_engine_apply_clean(gpap_engine *e, const int32_t *decisions_host, int32_t L);

/* Entry point 2 — the whole randomized decide+propagate trajectory per row, one launch.
 * `order` is P variable indices (0-based), support variables first; a decision group never
 * straddles the n_support boundary. Polarity is a stateless hash of (seed, row, var), so a run
 * is reproducible from `seed` alone. Returns the max decision rounds any row used.
 * `n_support` must lie in [0, P] (checked on both variants); order entries must be in
 * [0, num_vars) — the host variant checks, the `_dev` one cannot (cross-row corruption as above). */
gpap_status gpap_engine_trajectory(gpap_engine *e, const int32_t *order_host, int32_t P,
                                   int32_t n_support, int32_t B, int64_t seed, int soft,
                                   int32_t *max_rounds_out);
gpap_status gpap_engine_trajectory_dev(gpap_engine *e, const int32_t *order_dev, int32_t P,
                                       int32_t n_support, int32_t B, int64_t seed, int soft,
                                       int32_t *max_rounds_out);

/* Incremental-units hook (the entailed-clause miner): reset(1) + apply(units) + recache. */
gpap_status gpap_engine_recache_flush(gpap_engine *e);

/* How this engine's resets executed: *full_out = K*M broadcasts run, *lite_out = broadcasts
 * skipped because the rows already held the baseline packed words (after a CLEAN or a queued
 * launch). A reset, and the start of each queued call, counts one. A non-zero lite count is the
 * proof the optimization engaged. */
void gpap_engine_reset_stats(const gpap_engine *e, int64_t *full_out, int64_t *lite_out);
/* How much of this engine's checking and probing ran on the QUEUE (docs/ENGINE.md): launches
 * made, assumption sets they took, and the propagate kernel of the last one (GPAP_MODE_AUTO if
 * none; gpap_engine_mode is the dispatch rule's again once a queued call ends). The counts stay
 * zero where the calls ran in chunks: under $GPAP_QUEUE=0 or $GPAP_CLEAN=0, on a backend
 * without the queue kernel, and for calls that read row state. A non-zero count is the proof
 * the queue engaged. Any out pointer may be NULL. */
void gpap_engine_queue_stats(const gpap_engine *e, int64_t *launches_out, int64_t *jobs_out,
                             gpap_mode *mode_out);
int gpap_engine_flush_conflict(const gpap_engine *e);
gpap_status gpap_engine_flushed_assignment(gpap_engine *e, int8_t *out_host); /* (2N,) */

/* ------------------------------------------------------------------ batched checking
 * Entry point 1, packaged: any number of assumption sets to their BCP fixpoints, chunked
 * internally, results in input order — THE chunk loop of both faces (cpp/src/check.cpp). */

/* Sets are FLATTENED DIMACS literals: set i is lits[offsets[i] .. offsets[i+1]), offsets has
 * n+1 entries with offsets[0] == 0 (an empty set propagates to the units flush). The whole
 * input is validated before any launch. `chunk` is the rows of engine state a launch uses
 * (one set per row in a chunked launch); <= 0 sizes it. Outputs, host buffers:
 *   conflict_out    (n,)     int8, required — the set (with its implications) falsifies a clause
 *   propagated_out  (n,)     int32, required — implications BCP derived beyond the assumptions
 *   assign_out      (n, 2N)  int8, or NULL — 1 where that literal index is TRUE
 *   sat_out         (n, M)   int32, or NULL — surviving literals per clause
 * `conflict_out` is exact for every set, and so is everything else on a non-conflicted set
 * (confluence). On a conflicted set the other fields are a snapshot of where BCP stopped, which
 * the chunk size can move (it feeds the kernel dispatch): compare those on `conflict_out`.
 * With neither `assign_out` nor `sat_out` the sets run on the queue (a few rows, each taking
 * set after set and restoring itself) when it engages: more sets than its rows, $GPAP_QUEUE and
 * $GPAP_CLEAN not 0, a backend with the queue kernel. After GPAP_OK the engine is as
 * gpap_engine_reset(e, R) leaves it, R being the queue's rows: every row at the baseline, its
 * kernel the dispatch rule's (gpap_engine_queue_stats says whether it ran). Under a memory limit it
 * may hold more memory than that reset would leave it: the rows of a bigger call before, which
 * gpap_engine_trim gives back. Otherwise, and for a call that reads row state, the sets run in
 * chunks, one row per set: without `sat_out` every launch is gpap_engine_apply_clean, so afterwards
 * the engine refuses a packed readout until its next reset or plain launch; `sat_out` takes the
 * plain kernel. */
gpap_status gpap_check_sets(gpap_engine *e, const int32_t *lits, const int64_t *offsets,
                            int64_t n, int32_t chunk, int8_t *conflict_out,
                            int32_t *propagated_out, int8_t *assign_out, int32_t *sat_out);

/* Assumption sets one chunked launch holds (a call that reads row state; a flags-only call runs
 * on the queue, which sizes its own rows): the engine's per-row state (gpap_row_bytes) plus
 * the (chunk, max_lits) int32 decision matrix this entry point allocates, read against LIVE
 * free memory and the memory limit, capped by gpap_default_k_cap and never larger than n_sets.
 * 0 when not even one set fits, gpap_last_error saying why: gpap_check_sets then fails with
 * GPAP_ERR_MEMORY rather than run a one-row batch. */
int64_t gpap_check_chunk_size(gpap_engine *e, int64_t n_sets, int64_t max_lits);

/* ------------------------------------------------------------------ vivification
 * Shorten clauses the formula implies (learned clauses, say): the walk tests each clause's
 * literals in the order given, on the clause as it stands after the removals before, and a
 * literal l goes when "l true, every other literal still in the clause false" propagates to a
 * conflict (cpp/kernels/bcp.py, the vivify kernels; docs/ENGINE.md §6b, the queue it runs
 * on; docs/findings/VIVIFY_FINDINGS.md §9, which rule and formula to choose). */

/** How to vivify. Every field is optional and 0 is its default, so `{0}` and a NULL options
 *  pointer are the same call: the walk, window 8, no budget. */
typedef struct {
    double  seconds;   /* wall-clock budget, 0 = none. A launch on a device with a clock stops
                        * itself at it, elsewhere it is checked between launches. A row finishes
                        * the clause it holds, so a call can end later than the budget, by its
                        * start-up and one clause on each row that runs (issue 108). The call
                        * ends with the clauses that finished (gpap_vivify_stats::walked), the
                        * longest ones, and every other clause keeps every literal. The update
                        * `replace` asks for comes after, on top of the budget */
    int32_t window;    /* the walk's tests share one base propagation among this many
                        * consecutive positions, on two rows a clause; 1 = no sharing, one row a
                        * clause, as where no clause is longer than the window; 0 = the default,
                        * 8. The flags are the same at every window */
    int32_t prefix;    /* 1 = the prefix rule instead of the walk: one propagation a clause,
                        * each literal read under the kept ones before it, false; usually a
                        * weaker result, also sound (on one clause either rule may keep fewer
                        * literals). `window` is not used then, but must still be >= 0.
                        * 0 = the walk */
    int32_t mark;      /* a number of the caller's, 1 to GPAP_MARK_NONE - 1 (its count of calls or
                        * rounds, say), put on every clause of 3 or more literals the call uses:
                        * one that is the first to set a literal, or that conflicts
                        * (gpap_engine_clause_marks reads them). 0 = no marks */
    const int64_t *replace;  /* (n,) the id of the engine's clause that each clause is
                        * (gpap_engine_clause_ids), or -1 for one that is not the engine's: when
                        * the call ends, each named clause that lost a literal is replaced in the
                        * engine's formula by what is left of it. NULL = results are only
                        * reported */
} gpap_vivify_options;

/** What a call did. */
typedef struct {
    int64_t clauses;   /* asked */
    int64_t walked;    /* finished: all of them unless the budget cut the call */
    int64_t tests;     /* the walk's tests, one per literal tested, the same at every window
                        * (a window's shared base is not one); the prefix rule's, one per
                        * literal it sets false and propagates */
    int64_t assumed;   /* literals set by assumption, a window's base included, so fewer with a
                        * window; the call adds them to gpap_counters::decs, and every other
                        * literal it adds to `props` was implied */
    int64_t removed;   /* literals removed, over the clauses walked */
    int64_t shortened; /* clauses that lost a literal */
    int32_t stop;      /* gpap_probe_stop: COMPLETE, or DEADLINE where the budget cut the call */
    double  seconds;
} gpap_vivify_stats;

/** Vivify `n` clauses, flattened DIMACS literals `lits` with (n+1,) `offsets`, as
 *  gpap_check_sets takes sets. keep_out (offsets[n],) int8: 1 = the literal stays; a clause
 *  keeps at least one. The flags depend only on each clause, its order and the formula, never
 *  on rows, blocks or the window. Clauses are handed out longest first, ties in input order: a
 *  clause's tests run one after another on one row, so a launch ends no sooner than its longest
 *  clause, and a row cannot stop inside a clause. The walk's time on one clause grows with the
 *  square of its length (the prefix rule's with the length), so on a GPU whose watchdog kills
 *  long kernels one very long clause can outlast it: filter such clauses, or give them the
 *  prefix rule (issue 108). `stats_out` may be NULL. Runs on the queue (gpap::QueuedCall) and
 *  leaves the engine as a queued gpap_check_sets does. GPAP_ERR_ARG for options out of range;
 *  GPAP_ERR_MEMORY where the memory limit leaves no row beside the call's launch buffers,
 *  which hold every clause at once (up to the queue's cap), so under a small limit or budget,
 *  where gpap_check_sets falls back to chunks, a call of many clauses is refused: split it;
 *  GPAP_ERR_KERNEL, the one cause named in the message, where the backend lacks the kernel or
 *  the queue does not engage: the call has no chunked path, so it is refused under
 *  $GPAP_QUEUE=0 or $GPAP_CLEAN=0, and where the formula's own units conflict or it has an
 *  empty clause.
 *
 *  With `replace` the call ends with one gpap_engine_update_clauses, if any named clause was
 *  shortened: it removes those ids and adds what is left of each clause, in the call's order, so
 *  they take the next ids in that order. That is always safe, a sampler's models included: what
 *  is left follows from the formula, the units given to gpap_assume_units and every literal the
 *  baseline had fixed (which clauses removed since may have implied: gpap_engine_update_clauses),
 *  and implies the clause it replaces. So it stands for that clause from then on, with its mark: a
 *  caller that must keep a clause (one the others do not imply) must keep its replacement. After
 *  the update the formula's own units may conflict (gpap_engine_flush_conflict). GPAP_ERR_ARG,
 *  before anything runs, for an id no clause has, one named twice, or a clause whose literals are
 *  not the named one's, each once, in any order. Where the update fails (GPAP_ERR_MEMORY, say) the
 *  call returns its status, the formula stays as it was, and keep_out and stats_out hold the
 *  results. A caller with more to change saves an update by leaving `replace` NULL and making one
 *  of its own, whose new clauses start with the mark 0, whatever they stand for. */
gpap_status gpap_vivify(gpap_engine *e, const int32_t *lits, const int64_t *offsets, int64_t n,
                        const gpap_vivify_options *opts, int8_t *keep_out,
                        gpap_vivify_stats *stats_out);

/** A clause of 1 or 2 literals carries no mark and reads as this, the largest number, so a rule
 *  "drop what was last marked before x" never picks one. */
#define GPAP_MARK_NONE ((int32_t)0x7fffffff)

/** The marks of the engine's clauses, one per clause in the order of gpap_engine_clause_ids: the
 *  number of the last vivify call that marked the clause (gpap_vivify_options::mark), 0 when none
 *  has since it was added. A mark stays with its clause when others are removed or added, and goes
 *  to the clause that gpap_vivify_options::replace puts in its place.
 *  What a call found needs only the clauses it marked and those that carry no mark: remove the
 *  others (gpap_engine_update_clauses), and every propagation of the call that conflicted still
 *  does; where the call replaced nothing, it gives the same flags again. Of two
 *  clauses that would set the same literal the first marks, and which is first can change from run
 *  to run. A clause vivified while it is in the formula can mark itself. The first marking call
 *  takes 4 bytes a clause of 3 or more literals on the device, which the engine keeps. */
gpap_status gpap_engine_clause_marks(gpap_engine *e, int32_t *marks_out);

/** The clauses whose ids are `from` or later, which are the last ones: `n_out` gets how many, and
 *  `ids_out` and `marks_out` their ids and marks, as gpap_engine_clause_ids and
 *  gpap_engine_clause_marks give them. Any of the three may be NULL, so a call for the count alone
 *  sizes the arrays. For a caller that looks only at the clauses it added, from the first one's
 *  id: the call costs what those are, not what the formula is. GPAP_ERR_ARG for a negative id; one
 *  past the last clause's is no error and gives no clause. */
gpap_status gpap_engine_clauses_from(gpap_engine *e, int64_t from, int64_t *ids_out,
                                     int32_t *marks_out, int32_t *n_out);

/* ------------------------------------------------------------------ probing
 * The combinatorial form of entry point 1 — "which k-subsets of this literal set conflict" —
 * behind failed-literal detection, entailed-clause mining, backbone extraction and lookahead.
 * If assuming (a, b) drives BCP to a conflict the formula entails (~a | ~b); the ABI returns
 * the ASSUMPTIONS that conflicted and the application negates. Candidates are counted EXACTLY
 * and checked against the ceiling BEFORE anything is generated, then generated one chunk at a
 * time — a materialized enumeration is terabytes at width 3. */

/** One sweep's result: conflicting tuples + what it cost. Free with gpap_probe_free. */
typedef struct gpap_probe gpap_probe;

/** Why a sweep stopped. */
typedef enum {
    GPAP_PROBE_COMPLETE = 0,  /* the whole enumeration was probed */
    GPAP_PROBE_CEILING  = 1,  /* candidates exceeded max_tuples */
    GPAP_PROBE_DEADLINE = 2,  /* the wall-clock budget expired, inside a launch or between two */
    GPAP_PROBE_UNSAT    = 3   /* the formula's own units already conflict; nothing to probe */
} gpap_probe_stop;

/** How to sweep, and when to stop. Every field is optional and 0 is its default, so `{0}` and a
 *  NULL options pointer are the same sweep. */
typedef struct {
    double  seconds;       /* wall-clock budget. A queued launch on a device with a clock
                            * stops itself at it, and the sweep ends with the sets that
                            * finished; otherwise (sets in chunks, or no clock) it is checked
                            * BETWEEN launches, a soft bound a sweep passes by up to about one
                            * launch, which it keeps short.
                            * Where a sweep stops depends on the device's speed
                            * (docs/ENGINE.md §6b) */
    int64_t max_tuples;    /* probe at most this many candidates (EXACT count, before generation):
                            * the budget that stops a sweep at the same tuple on every device */
    int32_t batch;         /* rows of engine state a launch uses (a chunked launch probes one
                            * tuple per row, a queued one many); 0 = size it */
    int32_t same_var;      /* 1 = keep tuples with two literals of one variable (they conflict
                            * regardless of the formula); 0 = drop them. Named for the opt-out. */
    int32_t refuse_over_max; /* 0 (default) = max_tuples is a WORK BUDGET: probe that many, report
                            * exhausted = 0 (sound, not complete). 1 = refuse the sweep outright. */
} gpap_probe_options;

/** What a sweep did. `exhausted` is the one that licenses a negative result: it means every
 *  candidate was probed, so "no conflict of this width" is a PROOF, not an absence of evidence. */
typedef struct {
    int64_t total;      /* candidates the full enumeration has (after distinct_vars) */
    int64_t probed;     /* candidates actually probed — a prefix of the enumeration */
    int64_t conflicts;  /* how many of those conflicted AND were reported */
    int32_t exhausted;  /* 1 iff probed == total and nothing cut the sweep short */
    int32_t stop;       /* gpap_probe_stop */
    double  seconds;
} gpap_probe_stats;

/** Probe every `k`-subset of `pool` (DIMACS literals). `pool = NULL` means EVERY literal the
 *  formula's own unit propagation left undetermined. Pass NULL options for the defaults. */
gpap_status gpap_probe_combinations(gpap_engine *e, const int32_t *pool, int32_t pool_n,
                                    int32_t k, const gpap_probe_options *opts,
                                    gpap_probe **out);
/** Probe an explicit (n, k) row-major matrix of DIMACS literals — for callers that build their
 *  own candidates. `same_var` is IGNORED here and `total` is the matrix's own row count. */
gpap_status gpap_probe_tuples(gpap_engine *e, const int32_t *tuples, int64_t n, int32_t k,
                              const gpap_probe_options *opts, gpap_probe **out);
/** How many k-subsets `pool` has, EXACTLY, without generating any — check a ceiling against
 *  this before enumerating. Saturates at INT64_MAX rather than wrapping past the ceiling.
 *  `pool = NULL` counts every free literal. Takes the sweep's options; only `same_var` is read. */
int64_t gpap_probe_count(gpap_engine *e, const int32_t *pool, int32_t pool_n, int32_t k,
                         const gpap_probe_options *opts);
void gpap_probe_free(gpap_probe *p);
void gpap_probe_stats_get(const gpap_probe *p, gpap_probe_stats *out);
/** The conflicting tuples, (conflicts, k) row-major DIMACS literals. Writes
 *  min(conflicts, capacity) TUPLES; `capacity` is in tuples, not ints. */
gpap_status gpap_probe_conflicts(const gpap_probe *p, int32_t *out, int64_t capacity);

/** The width-1 failed-literal fixpoint, the BCP-visible backbone: probe every free literal, fold
 *  the negation of each one that fails into the baseline as a unit, and go on until every free
 *  literal has been probed from the final root without a conflict. A fold happens between
 *  blocks of probes, so later probes start from the stronger root, and is followed by the
 *  literals it can have made fail (its neighbourhood) before the rest. The ROOT reached is
 *  unique: no order, batch or schedule changes it. Afterwards the engine's baseline is that root,
 *  every unit assumed as gpap_assume_units would leave it.
 *  The result is a gpap_probe of width 1 whose tuples are the FAILED literals, in the order they
 *  were found; the formula entails each one's negation. Which literals fail (a fold can settle a
 *  literal before it is probed) depends on the schedule, whose blocks are fixed counts: the list
 *  is a function of the formula, the same on every device, batch and memory limit, unless a
 *  budget cuts the call. Options: `seconds` and `max_tuples` bound the whole call, `max_tuples`
 *  counting probes over every pass; `batch` pins the rows; `same_var` and `refuse_over_max` are
 *  not read. Stats: `probed` = `total` = literals asked, each answered by a propagation or by
 *  a mark (gpap_fixpoint_stats::marked), `conflicts` = failed
 *  literals, `exhausted` = 1 iff the fixpoint was reached (a proof that no free literal fails),
 *  `stop` as for a sweep, GPAP_PROBE_UNSAT also when the folded units conflict.
 *  On the queue (docs/ENGINE.md) every row ends at the baseline, as gpap_engine_reset(e, R)
 *  leaves an engine, unless the folded units conflict: the rows then hold a conflicting
 *  baseline, and a reset comes before any readout of them. In chunks the engine ends as
 *  gpap_probe_combinations leaves it. On an error the baseline may already hold folded units,
 *  and a fold that failed part-way leaves it unsettled: discard the engine. */
gpap_status gpap_probe_fixpoint(gpap_engine *e, const gpap_probe_options *opts, gpap_probe **out);

/** What only a fixpoint reports; zeros for a gpap_probe from any other call. */
typedef struct {
    int64_t passes;    /* sweeps over the literals not yet shown at the current root; the last
                        * one found nothing */
    int64_t folds;     /* times failed literals were folded into the baseline */
    int64_t chased;    /* probes of a fold's neighbourhood, included in `probed` */
    int64_t launches;  /* launches of probes, one a block or a part of one (a fold's own two
                        * launches are not counted, nor a watchdog's slices inside one:
                        * gpap_engine_queue_stats counts those) */
    int64_t marked;    /* probes answered without a propagation, included in `probed`: the
                        * literal was true in a state that did not conflict at this root. Rows
                        * race for the marks, so it varies from run to run, as `launches` does
                        * where a kernel watchdog sizes launches by the clock or a deadline is
                        * near; nothing else does */
} gpap_fixpoint_stats;
void gpap_probe_fixpoint_stats_get(const gpap_probe *p, gpap_fixpoint_stats *out);

/** DIMACS literals whose variable the unit flush left undetermined. `count` is IN/OUT when `out`
 *  is non-NULL (capacity in, written out; too small is GPAP_ERR_ARG); out=NULL queries the count. */
gpap_status gpap_free_literals(gpap_engine *e, int32_t *out, int32_t *count);
/** Fold PROVEN units into the cached flush state in place, so later probes see a narrowed
 *  formula without a rebuild. Sound only if the literals really are entailed — not checked. */
gpap_status gpap_assume_units(gpap_engine *e, const int32_t *lits, int32_t n);

/* ------------------------------------------------------------------ sampling
 * THE solution-sampling chunk loop (reset(K) + trajectory + completion count), the config
 * bandit over it and the accounting around both — cpp/src/sample.cpp, one home for both faces.
 * The sampler BORROWS an engine that must outlive it; nothing else may drive that engine
 * meanwhile. Not thread-safe. A single-config run at a FIXED batch is a pure function of
 * (formula, options, seed): the RNG and shuffle are the library's own and delivery draws nothing
 * from that stream. The batch is NOT part of the seed — K defaults to the analytic bound over
 * LIVE free VRAM, so pin it (gpap_sampler_set_k) before comparing counts (a narrower run's rows
 * are a prefix of the wider one's). A portfolio run is machine-local: the bandit picks on
 * measured wall-clock throughput. */

/* One portfolio entry: how a trajectory decides. */
typedef struct {
    int32_t random_order;  /* 1 = uniform-random free variable (CMSGen's Algorithm 1; diverse).
                            * 0 = first free variable in index order — the gate-DAG order on a
                            *     Tseitin CNF; wins the search-heavy "service" family. */
    int32_t batch;         /* decisions per propagation round (B); < 1 is clamped to 1.
                            * B >= |support| makes the surviving rows exact rejection sampling
                            * (exactly uniform); smaller B weights solutions by their basin. */
    int32_t soft;          /* 1 = in-kernel risk-aware polarity: a large success-rate win on tight
                            * circuits and NOT UNIFORM (Barbarik rejects it) — opt-in on every
                            * face, never for a distribution claim. UNIFORMITY_FINDINGS.md §4b. */
} gpap_sample_config;

/* Why the run stopped. TARGET is the good case; the rest are safety valves, and which one fired
 * matters (a time-capped run and a hopeless run report the same count and opposite facts). */
typedef enum {
    GPAP_SAMPLE_STOP_TARGET = 0,     /* n_target delivered (after the measurement window) */
    GPAP_SAMPLE_STOP_TIME = 1,       /* time_limit_s elapsed */
    GPAP_SAMPLE_STOP_CHUNKS = 2,     /* max_chunks ran */
    GPAP_SAMPLE_STOP_ZERO_YIELD = 3, /* nothing found after every config + grace (and the
                                      * lookahead retry, when enabled) — target unreachable */
    GPAP_SAMPLE_STOP_UNSAT = 4       /* the construction flush already conflicted: the formula
                                      * PROVABLY has no models (not merely none found) */
} gpap_sample_stop;

/* Per-RUN options for gpap_sampler_run (seed and batch cap live on the HANDLE). {0} == NULL ==
 * every default; fields whose useful default is "on" are named for the OPT-OUT.
 *
 * `{0}` IS AN UNBOUNDED REQUEST: max_chunks, time_limit_s and grace_chunks are each "no bound"
 * at zero, so a default-constructed struct runs until the target is met -- which never happens
 * on a formula that yields nothing. A caller that needs a guaranteed return sets one of them.
 * grace_chunks had defaulted to 2 and been the de-facto safety net, at the price of ending
 * every budgeted run early. */
typedef struct {
    int64_t max_chunks;        /* 0 = unbounded */
    int64_t keep_cap;          /* rows KEPT per config for gpap_sampler_bits: 0 = none (count
                                * only), -1 = unlimited; the gather wall is billed to deliver_s */
    double  time_limit_s;      /* 0 = no limit (checked between chunks) */
    int32_t min_measure_chunks;/* some config must accumulate >= this many chunks before the
                                * target may stop the run (one chunk's rate is noisy); 0 -> 1 */
    int32_t grace_chunks;      /* OPT-IN early give-up: stop once every config has run (cold
                                * start) PLUS this many chunks have found nothing. 0 (the
                                * default) = never give up early; run out max_chunks /
                                * time_limit_s / the target. Defaulting it to 2 made every
                                * budget nominal -- a 60 s run could end after ~2 s and report
                                * zero on an instance the budget would have sampled. */
    int32_t verify;            /* 1 = re-check ON DEVICE that every completed row satisfies every
                                * clause: a self-test, off by default on every face, billed to
                                * verify_s. The C ABI reports (unsound_rows), never aborts. */
    int32_t retry_with_lookahead; /* 1 = after a zero-yield window, flip `soft` once and retry.
                                * OFF by default and named for what it opts into: the flip turns
                                * the NON-UNIFORM polarity on. stats.retried says if it fired. */
    int32_t support_only;      /* 1 = decide ONLY phase 1 (the support); 0 (default) = every
                                * variable. n_models / gpap_sampler_bits count FULLY assigned rows
                                * either way; n_support_complete is the support-complete count. */
} gpap_sampler_options;

/* Per-config outcome — the bandit's evidence, and the breakdown both faces report. */
typedef struct {
    int64_t models;     /* completed rows this config produced */
    int64_t attempts;   /* trajectories it ran (chunks x K) */
    int64_t chunks;
    int64_t kept_rows;  /* rows held for gpap_sampler_bits (<= keep_cap) */
    int64_t decs;       /* decision literals, from the engine's own counters */
    int64_t props;      /* literals assigned (decisions + implications) */
    double  wall_s;     /* sampling wall attributed to this config (delivery/verify excluded) */
} gpap_config_stats;

/* What a run did. sampling_s is THE clock every rate divides by; deliver_s (kept-row gathers)
 * and verify_s (the soundness self-test) are billed apart, so neither asking for rows nor
 * asking for verification can move samples/s (gpap.sampling's out_project_s / verify_sound_s). */
typedef struct {
    int64_t n_models;            /* completed rows over all configs */
    int64_t attempts;            /* trajectories over all configs */
    int64_t chunks;
    int64_t n_support_complete;  /* rows whose PHASE-1 variables completed (== n_models when
                                  * there is no support or it is a true independent support) */
    int64_t sound_rows_checked;  /* rows the verify re-check covered — the EVIDENCE behind a
                                  * verdict; 0 with verify on means it never ran, not a pass */
    int64_t unsound_rows;        /* rows that failed it (must be 0) */
    int32_t best_config;         /* index: highest models/wall among configs with
                                  * >= min_measure_chunks; its kept rows are gpap_sampler_bits(-1) */
    int32_t dominant_config;     /* index: most models produced */
    int32_t stop;                /* gpap_sample_stop */
    int32_t timed_out;           /* 1 = stopped on time_limit_s short of n_target */
    int32_t retried;             /* 1 = the zero-yield lookahead retry fired */
    int32_t lookahead_used;      /* the soft flag the FINAL window ran with (retry flips it) */
    int32_t rounds_max;          /* max decision rounds any chunk reported */
    double  rounds_mean;         /* mean over chunks */
    double  sampling_s;          /* the chunk loop alone */
    double  deliver_s;           /* kept-row gathers (keep_cap > 0) */
    double  verify_s;            /* the soundness self-test (verify = 1) */
} gpap_sample_stats;

/* Create a sampler over `e` (which must outlive it; nothing else drives it meanwhile). K = the
 * rows that fit the engine's memory budget, at most k_cap, unless pinned by set_k, sized here
 * and again at the start of every run; `k_cap` 0 = gpap_default_k_cap, > 0 verbatim, < 0
 * uncapped. `seed` seeds the RNG once; runs continue it. */
gpap_status gpap_sampler_create(gpap_engine *e, int64_t seed, int32_t k_cap,
                                gpap_sampler **out);
/* Frees the sampler and NOTHING ELSE — it never touches the borrowed engine, so it is safe from
 * a destructor that cannot prove the engine is alive. A kernel this sampler pinned stays pinned
 * (a pure launch flag); gpap_engine_set_mode(e, GPAP_MODE_AUTO) restores per-reset dispatch. */
void gpap_sampler_free(gpap_sampler *s);

/* The resolved batch (rows per chunk): the last run's, or the pin. */
int32_t gpap_sampler_k(const gpap_sampler *s);
/* Pin the batch (the Python face's pin_batch): any k > 0 holds K at k for every run. k <= 0
 * unpins, and the next run sizes the batch again. */
gpap_status gpap_sampler_set_k(gpap_sampler *s, int32_t k);
/* Restore the RNG to a known point, as after create with options.seed = seed. */
gpap_status gpap_sampler_reseed(gpap_sampler *s, int64_t seed);

/* Decision phase 1: 0-based variable indices decided (and completion-counted) first — the faces
 * pass the formula's `c ind` support. NULL/0 = one phase over every variable. Out-of-range is
 * rejected; order and duplicates do not matter. SET IT ONCE: each distinct support costs a pair
 * mask that lives until the engine dies; re-passing the same set is detected and free. */
gpap_status gpap_sampler_set_support(gpap_sampler *s, const int32_t *vars, int32_t n);
/* Columns of the kept rows: 0-based variables, in output order; NULL/0 (default) = every
 * variable. Takes effect at the NEXT run; bits() reads with the width its own run used. */
gpap_status gpap_sampler_set_columns(gpap_sampler *s, const int32_t *cols, int32_t n);

/* Run until `n_target` models are found, a valve fires, or — with several configs — the bandit's
 * measurement window completes. `configs` is the PORTFOLIO: each chunk runs ONE config at full
 * K, cold-starting each once, then decaying-epsilon-greedy on measured models/wall, exploiting
 * the winner past the target until min_measure_chunks accumulate. ONE config = no bandit (the
 * pinned-measurement mode). Kept rows are bucketed PER CONFIG (never a mixture). Resets
 * stats/buckets from any previous run; the RNG continues. `opts` NULL = every default. */
gpap_status gpap_sampler_run(gpap_sampler *s, int64_t n_target,
                             const gpap_sample_config *configs, int32_t n_configs,
                             const gpap_sampler_options *opts, gpap_sample_stats *stats_out);

/* Per-config breakdown of the last run; `i` in [0, n_configs). */
gpap_status gpap_sampler_config_stats(const gpap_sampler *s, int32_t i, gpap_config_stats *out);
/* Kept rows of config `i` (-1 = stats.best_config, the delivery rule), as (rows, n_cols)
 * row-major 0/1 uint8 over the set_columns order. Writes min(kept_rows, capacity) ROWS and
 * leaves the rest of `out` untouched. */
gpap_status gpap_sampler_bits(const gpap_sampler *s, int32_t i, uint8_t *out, int64_t capacity);

/* ------------------------------------------------------------------ selections + readout */

/* A pair mask marks the variables a completion test considers. `vars` are 0-based variable
 * indices, or NULL for "all variables". A mask lives until the engine is freed and cannot be
 * released (ceil(2N/32) int32 each): create one per variable set, never per chunk. */
gpap_status gpap_pair_mask_create(gpap_engine *e, const int32_t *vars, int32_t n_vars,
                                  int32_t *mask_id_out);

/* Row selection: slot = active AND no free variable under `mask_id`. GPAP_SLOTS slots exist so
 * a caller can hold "fully assigned" and "support complete" at once (slot 2 is a scratch slot
 * for ad-hoc readout). Returns the row count. */
#define GPAP_SLOTS 3

gpap_status gpap_select_complete(gpap_engine *e, int32_t mask_id, int32_t slot,
                                 int32_t *count_out);
/* Ascending row indices of a selection. Writes min(selection count, capacity) entries and
 * leaves the rest of `rows_out` untouched — there is no out-count, so pass the count
 * gpap_select_complete returned. A slot with no selection since the last reset writes nothing. */
gpap_status gpap_selection_rows(gpap_engine *e, int32_t slot, int32_t *rows_out,
                                int32_t capacity);
/* Put an EXPLICIT ascending row list in a slot, so the readout calls below can serve arbitrary
 * rows rather than only completed ones. */
gpap_status gpap_selection_set(gpap_engine *e, int32_t slot, const int32_t *rows,
                               int32_t n_rows);

/* Soundness: how many selected rows have ANY clause with sat_count == 0 (must be 0 for a
 * fully-assigned row). `max_rows` = 0 checks EVERY selected row; a positive bound checks a
 * prefix, and "0 unsound" then speaks only for that prefix. Cost is per row. */
gpap_status gpap_check_sound(gpap_engine *e, int32_t slot, int32_t max_rows,
                             int32_t *n_unsound_out);

/* (rows, n_cols) int8: 1 iff variable cols[j] (0-based) is TRUE in the i-th selected row, where
 * rows = min(selection count, max_rows). `max_rows` is the row capacity of `out_host`. */
gpap_status gpap_var_bits(gpap_engine *e, int32_t slot, const int32_t *cols, int32_t n_cols,
                          int8_t *out_host, int32_t max_rows);
/* (rows, 2N) int8 assignment rows for a selection (1 = that literal index is TRUE), same
 * min(selection count, max_rows) rule. */
gpap_status gpap_assignment_rows(gpap_engine *e, int32_t slot, int8_t *out_host,
                                 int32_t max_rows);
/* (K,) int8 each; either pointer may be NULL. `capacity` is the row capacity of the non-NULL
 * buffers: these write K entries, so a capacity below gpap_engine_k() is GPAP_ERR_ARG rather
 * than a silent truncation or a heap smash. */
gpap_status gpap_flags(gpap_engine *e, int8_t *active_out, int8_t *conflict_out,
                       int32_t capacity);
/* (K,) int32 unit-propagation implications of the last launch (assigned minus decisions).
 * `capacity` as above. */
gpap_status gpap_num_propagated(gpap_engine *e, int32_t *out_host, int32_t capacity);
/* (rows, M) int32 sat_count (= non-falsified literal count) per clause, in the order of
 * gpap_engine_clause_ids, for `n_rows` explicit row indices — inspection/tests. Long clauses read
 * their packed word; binary and unit clauses are synthesized from the row's assignment bitmap. */
gpap_status gpap_sat_rows(gpap_engine *e, const int32_t *rows, int32_t n_rows, int32_t *out_host);

/* (rows, num_long) RAW packed words (sat_count | sum << SHIFT), unmasked, LONG clauses only —
 * binary/unit clauses have no per-row words. An int32 word is zero-extended. Tests/debugging:
 * this is the CLEAN-mode identity gate's readout (gpap_engine_num_long gives the row width). */
gpap_status gpap_packed_rows(gpap_engine *e, const int32_t *rows, int32_t n_rows,
                             int64_t *out_host);

/* ------------------------------------------------------------------ counters + sizing */

typedef struct {
    int64_t ops;       /* occurrence entries processed */
    int64_t props;     /* literals assigned (decisions + implications) */
    int64_t decs;      /* decision literals */
    int64_t launches;  /* kernel launches through the two entry points */
} gpap_counters;

gpap_status gpap_counters_get(gpap_engine *e, gpap_counters *out);
void gpap_counters_reset(gpap_engine *e);

/* ------------------------------------------------------------------ batch sizing
 * THE one implementation of "how big a batch fits" (cpp/src/calibrate.cpp); consumers in any
 * language call these rather than re-deriving the arithmetic. There is deliberately no
 * formula-bytes helper: gpap_mem_available() already reports memory free AFTER the formula was
 * uploaded, so deducting it again would double-count.
 * The engine-less queries here answer for the backend a NEW engine gets ($GPAP_BACKEND). Under
 * opencl two things differ, because OpenCL cannot report them (docs/OPENCL.md): the budget
 * starts from the device's TOTAL memory, and the resident-warp count is 0. The device also
 * limits one buffer's size, which the engine's own sizers (probe, check, sampler) respect and
 * gpap_compute_k_safe does not: size an explicit K for opencl with gpap_check_chunk_size. */

/* The default budget a new engine's call is sized within, its rows and what the call allocates
 * beside them (a readout slice, its row lists): free memory less the memory reserve
 * (gpap_set_mem_reserve, below), times `fraction` (1 is the engine's own default budget; on
 * opencl, a share of the total stands in for free memory), capped by GPAP_VRAM_BUDGET_MIB when
 * that is set to a positive integer. The cap is for CROSS-CARD REPRODUCTION — a memory-bound K
 * sizes larger on a larger card — and is a ceiling only: a card with less free memory still
 * reports less. Unset = no cap. Under a memory limit (below), also at most the limit less what
 * GPAP holds on the device, to which `fraction` does not apply; on opencl the limit takes the
 * place of the share of the total. 0 on error. */
int64_t gpap_mem_available(int device, double fraction);

/* ------------------------------------------------------------------ device memory
 * What GPAP holds on a device, and a limit on it (docs/ENGINE.md §7). `device` is an ordinal of
 * the backend $GPAP_BACKEND names now, as for gpap_mem_available; the count covers every engine
 * this process has there. What GPAP holds is counted, buffer by buffer, not estimated. It is
 * not the driver's own context and kernel code, nor memory the caller owns (`_dev` pointers). */

/* Where the limit in force came from. */
typedef enum {
    GPAP_LIMIT_NONE = 0,    /* no limit */
    GPAP_LIMIT_ENV = 1,     /* $GPAP_MEM_LIMIT, read on every call */
    GPAP_LIMIT_API = 2      /* gpap_set_mem_limit, which overrides the variable */
} gpap_limit_source;

/* Cap what GPAP's engines hold on `device`, summed over engines: "8G", "512M", "1.5G", "8GiB",
 * "8GB", "100000B" (binary units: 1G = 1024^3 bytes; case is ignored) or "75%" of the device's
 * total; "none" for no limit even if GPAP_MEM_LIMIT is set; NULL to follow GPAP_MEM_LIMIT again.
 * The limit is a ceiling: where GPAP measures free memory (cuda) it also stays inside that, and
 * where it cannot (opencl) the limit takes the place of the default share of the total. An
 * allocation that would pass it fails with GPAP_ERR_MEMORY; a batch that fits no row under it
 * fails when it is sized. It applies from each engine's next allocation and sizing: nothing is
 * freed to meet it. GPAP_ERR_ARG, the reason in gpap_last_error, for a malformed spec. */
gpap_status gpap_set_mem_limit(int device, const char *spec);
/* Check a spec without setting it: *bytes_out (may be NULL) gets its bytes on a device of
 * `total_bytes`, 0 for "none" and for a share when total_bytes <= 0. */
gpap_status gpap_parse_mem_limit(const char *spec, int64_t total_bytes, int64_t *bytes_out);
/* The limit in force on `device` now, in bytes: 0 = none, -1 = it cannot be resolved (a
 * malformed GPAP_MEM_LIMIT, or a share of a device whose total is unknown; gpap_last_error says
 * which), and every engine creation on the device then fails as well. And its source. */
int64_t gpap_mem_limit(int device);
gpap_limit_source gpap_mem_limit_source(int device);
/* The memory reserve: what GPAP leaves free on `device` for what it cannot count (other
 * processes and the desktop, the caller's own tensors, kernel code loaded at a first launch).
 * The default batch is sized from free memory less the reserve, and where GPAP measures free
 * memory (cuda) an allocation that would leave less than half the reserve free fails with
 * GPAP_ERR_MEMORY (the other half is slack for what the sizing cannot see), because a driver
 * that pages device memory to the host (WSL2) would otherwise slow down instead of failing.
 * Under a limit it still applies: the limit is a ceiling on what GPAP holds, the reserve what
 * it leaves free. `spec` has the limit's grammar ("1G", "512M", "5%" of the total); "none"
 * for no reserve even if GPAP_MEM_RESERVE is set; NULL to follow GPAP_MEM_RESERVE again, and
 * with neither the library's default. GPAP_ERR_ARG, the reason in gpap_last_error, for a
 * malformed spec. */
gpap_status gpap_set_mem_reserve(int device, const char *spec);
/* The reserve in force on `device` now, in bytes; -1 if it cannot be resolved, as for
 * gpap_mem_limit. */
int64_t gpap_mem_reserve(int device);
/* Bytes GPAP's engines hold on `device` now, and the most they held since the last reset. */
int64_t gpap_mem_held(int device);
int64_t gpap_mem_peak(int device);
void gpap_mem_reset_peak(int device);
/* Trail slots one row needs — THE rule (cpp/src/calibrate.cpp), which the engine's allocator
 * calls too. A function of the variable count ALONE: every push is deduplicated through the
 * assignment bitmap, so a variable contributes at most one entry. Hence there is no ceiling on
 * the decision batch B anywhere in the engine. */
int32_t gpap_trail_cap(int32_t num_vars);
/* Device bytes ONE row of engine state costs — the exact allocation list, not an estimate.
 * Pass trail_cap <= 0 for the default. `num_long` is gpap_formula_info.num_long, NOT
 * num_clauses: only clauses of length >= 3 carry a packed word. Passing the total is silent
 * and shrinks the batch (measured; docs/findings/BINARY_OCC_FINDINGS.md). `shift` is the
 * packed word's layout (gpap_formula_info.shift, or gpap_engine_shift under a pin): the int64
 * word, 32, costs 8 bytes a long clause and an int32 word 4. */
int64_t gpap_row_bytes(int32_t num_long, int32_t N, int32_t shift, int32_t trail_cap);
/* Largest K fitting `bytes` for a formula shape. `cap` <= 0 means uncapped.
 * `num_long` and `shift` as above — gpap_formula_info.num_long, not num_clauses. */
int32_t gpap_compute_k_safe(int32_t num_long, int32_t N, int32_t shift, int64_t bytes,
                            int32_t cap);
/* THE default batch cap — the `cap` above for a caller who does not want to think about K: a
 * number of rows per warp `device` keeps resident, so it differs from card to card, and a fixed
 * number where the resident warps are unknown (opencl). A saturation limit, not a memory bound:
 * gpap_compute_k_safe is what keeps a chunk inside VRAM. Pin K to compare runs across cards. */
int32_t gpap_default_k_cap(int device);
/* Resident-warp count of the device (SMs x warps per SM) — the ceiling on rows a SCALAR launch
 * can have in flight at once, and so the small-batch term of the dispatch rule below. 0 under
 * opencl, so small formulas run SCALAR there at any batch. */
int32_t gpap_resident_warps(int device);
/* Which propagate kernel a chunk of `batch` rows of an M-clause formula should run: 1 = WAVE,
 * 0 = SCALAR. THE dispatch rule, defined once (cpp/src/calibrate.cpp); it keys off M, not the
 * batch. Confluence makes the choice a pure launch flag: it can only change speed. */
int32_t gpap_dispatch_wave(int32_t num_clauses, int32_t batch, int device);

const char *gpap_last_error(void);

/* The library's semantic version (the CMake project version). It says which RELEASE this is,
 * nothing about which BUILD: use gpap_build_id() for that. */
const char *gpap_version(void);

/* Identity of this exact BUILD: "<version>+<16 hex>", the hex fingerprinting the bytes of the
 * loaded libgpap ("<version>+unknown" if it cannot locate its own file). Key anything that
 * CACHES a measurement on this, never on gpap_version(): a version literal changes only when
 * someone remembers to change it. Hashed once, cached for the process. */
const char *gpap_build_id(void);

#ifdef __cplusplus
}
#endif
#endif /* GPAP_H */
