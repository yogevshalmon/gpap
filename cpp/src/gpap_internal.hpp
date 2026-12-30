/* Internal plumbing: error helpers, RAII device buffers and the engine/formula layouts. The
 * device itself is behind gpu_api.hpp. */
#ifndef GPAP_INTERNAL_HPP
#define GPAP_INTERNAL_HPP

#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#include "gpap/gpap.h"
#include "gpu_driver.hpp"
#include "host_clauses.hpp"
#include "memory.hpp"
#include "queue_blocks.hpp"

namespace gpap {

const char *get_error();          /* set_error is public: gpap/gpu_api.hpp */

/* The share of the default budget on a device that reports only its total memory, not its free
 * memory: the OpenCL plug (mem_budget's `share`, which engine_batch and gpap_mem_available pass
 * there). The total stands in for free memory and still counts what is already taken (the
 * driver's context, other processes, a display), which GPAP cannot see, so this share is the
 * margin for it. Nowhere else: a CUDA device reports its free memory and takes all of it less the
 * reserve (share 1, memory.hpp), and under a limit no share applies. The share was not measured
 * on OpenCL (docs/findings/MEMORY_FINDINGS.md §9). Defined once so a formula cannot pick a
 * different batch per entry point. */
constexpr double kTotalShare = 0.80;

/* Guard for packed-derived readouts after a CLEAN launch (engine.cpp; used by readout.cpp). */
gpap_status engine_reject_if_packed_is_baseline(gpap_engine *e, const char *what);

/* DIMACS literal -> internal 2N index, or -1 if out of range: the one conversion every
 * DIMACS-speaking entry point shares. The magnitude is taken in int64 because
 * std::abs(INT32_MIN) is undefined and INT32_MIN reaches this from the public API. */
inline int64_t lit_index_from_dimacs(int32_t lit, int32_t num_vars) {
    if (lit == 0) return -1;
    const int64_t v = lit > 0 ? (int64_t)lit : -(int64_t)lit;
    if (v > num_vars) return -1;
    return 2 * (v - 1) + (lit < 0 ? 1 : 0);
}

/* The inverse: internal 2N index -> signed DIMACS literal, for an index the conversion above
 * returns (never -1). */
inline int32_t dimacs_from_lit_index(int32_t idx) {
    const int32_t v = idx / 2 + 1;
    return (idx & 1) ? -v : v;
}

#define GPAP_TRY(expr)                                                                   \
    do {                                                                                 \
        gpap_status _st = (expr);                                                        \
        if (_st != GPAP_OK) return _st;                                                  \
    } while (0)

/* Run an entry point's body so a C++ exception becomes a gpap_status instead of escaping into
 * std::terminate(). Used where caller- or file-derived sizes reach a host container. */
template <typename F>
gpap_status guard_entry(const char *what, F &&body) {
    try {
        return body();
    } catch (const std::bad_alloc &) {
        set_error("%s: out of host memory", what);
        return GPAP_ERR_MEMORY;
    } catch (const std::exception &ex) {
        set_error("%s: %s", what, ex.what());
        return GPAP_ERR_ARG;
    } catch (...) {
        set_error("%s: unknown host-side failure", what);
        return GPAP_ERR_ARG;
    }
}

/* A device buffer that grows and frees itself: THE way the engine allocates, so every byte it
 * holds is counted (memory.hpp). It remembers the holder that counted it, and through it the
 * plug, so it can be released without the engine at hand. */
struct DevBuf {
    MemHolder *owner = nullptr;
    GpuMem ptr = 0;
    size_t bytes = 0;
    MemKind kind = MemKind::ROWS;            /* the count it goes on (memory.hpp, MemKind) */
    size_t row_bytes = 0;                    /* a row buffer's row width; 0: a plain buffer */

    /* Grows only; keeps the allocation if big enough and plain (one last taken as a row buffer
     * is taken again: its pieces would not be one range). It frees the old buffer before it
     * takes the new one, so a grow never holds both. GPAP_ERR_MEMORY when the device's limit,
     * or the device, has no room. */
    gpap_status reserve(MemHolder &h, size_t n);
    /* The same for a ROW BUFFER of `rows` rows of `row_bytes` (Gpu::alloc_rows), which a plug
     * may hold in pieces of whole rows. Kept only at the same row width: its pieces were cut
     * for rows of that width, and rows of any other would sit at other offsets than the ones a
     * kernel and a transfer compute from the pieces (a wider one would even span two). */
    gpap_status reserve_rows(MemHolder &h, size_t rows, size_t row_bytes);
    gpap_status zero();
    void release();
    ~DevBuf() { release(); }

    DevBuf() = default;
    explicit DevBuf(MemKind k) : kind(k) {}
    DevBuf(const DevBuf &) = delete;
    DevBuf &operator=(const DevBuf &) = delete;
};
/* A buffer the engine builds once and trim keeps: the formula's side of the ledger. */
struct FormulaBuf : DevBuf {
    FormulaBuf() : DevBuf(MemKind::FORMULA) {}
};
inline GpuArg buf(const DevBuf &b, size_t offset = 0) { return buf(b.ptr, offset); }

/* The memory budget one batch may take out of `free_bytes`: what the reserve leaves, times
 * `share` (1 on a measured device, kTotalShare on an unmeasured total), under the
 * $GPAP_VRAM_BUDGET_MIB cap: gpap_mem_available's rule, for a caller that already holds a
 * device. */
int64_t mem_budget(int64_t free_bytes, int64_t reserve, double share);
/* GPAP_VRAM_BUDGET_MIB in bytes, the ceiling mem_budget applies; 0 = none. */
int64_t mem_budget_cap();
/* Rows of `per_row` bytes that fit `bytes`, at most `cap` (<= 0: no cap), at least one. */
int32_t rows_fitting(int64_t bytes, int64_t per_row, int32_t cap);
/* gpap_default_k_cap's rule for one GPU library: rows per resident warp, or the fixed cap where
 * the library cannot count them. */
int32_t default_k_cap(const GpuDriver *driver, int device);
/* The same rule for an engine: it asks the engine's own device, which may be a host's plug. */
int32_t default_k_cap(const Gpu &gpu);
/* gpap_dispatch_wave's rule for one GPU library. An engine passes the library it was created
 * on, never $GPAP_BACKEND, which may have changed since. */
int32_t dispatch_wave(const GpuDriver *driver, int32_t num_clauses, int32_t batch, int device);
/* The same rule for an engine: it asks the engine's own device (gpu.resident_warps()), which may
 * be a host's plug opened through no library of ours. */
int32_t dispatch_wave(const Gpu &gpu, int32_t num_clauses, int32_t batch);
/* THE automatic kernel choice of an engine for K rows: dispatch_wave on its own device, and
 * SCALAR on a device that cannot run WAVE. Every per-engine choice calls this. */
gpap_mode dispatch_mode(gpap_engine *e, int32_t K);
/* GPAP_ERR_KERNEL, naming the backend, if the engine's plug has no trajectory kernel: a
 * sampler refuses at creation rather than at its first launch. */
gpap_status engine_require_trajectory(gpap_engine *e);
/* THE batch an engine sizes for itself — probing, checking and the sampler all call this, so
 * none can skip a bound: size_rows (memory.cpp) over the engine's device, for rows whose state
 * plus `extra_row_bytes` the caller allocates per row fit beside `reserve_bytes` it allocates
 * once (the queue's launch buffers); at most `cap` (0 = gpap_default_k_cap, < 0 = none). It
 * records the bound that set the batch (e->bound). 0, the message set, when not even one row
 * fits, the device cannot report its memory or the limit is malformed: the caller fails with
 * e->sizing_status rather than run one row. `extra_in_staging` says where the per-row bytes go:
 * true when the caller stages them in staging_a (the decision matrix gpap_apply stages for
 * probing and checking), false when they get a buffer of their own (the queue's sums). Only the
 * cut on a measured device under the default budget reads it: there a staged call reuses what
 * staging_a already holds, but bytes in a buffer of their own are new, and counting them
 * against staging_a would let the call outgrow the room it was sized for. */
int32_t engine_batch(gpap_engine *e, int64_t extra_row_bytes, int32_t cap,
                     int64_t reserve_bytes = 0, bool extra_in_staging = true);
/* Bytes a call's transients may take now on the engine's device: what the limit, or a host's
 * grant, leaves beside everything GPAP holds, and on a measured device what the reserve leaves
 * of free memory (under GPAP_VRAM_BUDGET_MIB, the cap less the engine's row-kind buffers), with
 * `reuse` bytes the transient frees before it grows counted back. INT64_MAX where none applies
 * (an unmeasured total without a limit). readout.cpp sizes its slices from it. */
int64_t engine_transient_room(gpap_engine *e, int64_t reuse);
/* gpap_engine_reset(e, K) for a caller that will take `keep` rows again (keep > K): under an
 * exact bound, or where the last sizing found no room beside the kept rows (refit_next), a
 * reset gives back row buffers bigger than its own K (ensure_state's `fit`), and
 * this spares those of up to `keep` rows. A chunk loop passes the rows of its first chunk, which
 * its sizing counted, so its short last chunk does not give them back for the next call to take
 * again. gpap_engine_reset is this with keep = K. */
gpap_status engine_reset_keeping(gpap_engine *e, int32_t K, int32_t keep);
/* Under a memory limit, whether a queued call or gpap_assume_units may leave the engine more rows
 * than it used: only while no other engine of GPAP's own (on its account) holds memory on the
 * device, whose next call would find the limit full. Never under a host's grant: a host that runs
 * several engines on a device reports one, and nothing tells an engine of the others. False
 * without a limit too, where nothing is given back in the first place. */
bool rows_may_stay(const gpap_engine *e);
/* gpap_engine_update_clauses for clauses that each stand for the one they replace: remove the `n`
 * clauses `ids` and add `n`, clause i in place of ids[i], whose mark it takes. For gpap_vivify's
 * `replace`, which has checked the ids; `what` names it in an error. n == 0 does nothing. */
gpap_status engine_replace_clauses(gpap_engine *e, const char *what, const int64_t *ids,
                                   const int32_t *flat_lits, const int32_t *clause_lens,
                                   int32_t n);

/* ---- The job queue (engine.cpp): entry point 1 for many sets on few rows. A row takes the next
 * set as it finishes one and puts back the words it touched, so a launch does not wait for its
 * deepest set and nothing is reset between sets. The calls that only need a flag and a count
 * per set run on it (probe.cpp, check.cpp); a caller that reads row state afterwards cannot.
 * A queued call is one QueuedCall: begin, then next_block and launch once per block. Until it
 * ends, when the object goes, on every return path, the engine refuses every call that would
 * change the rows or the kernel (gpap_engine::queued_call). */

/* Sets one queued launch may take: bounds the job counter and the per-launch buffers. */
constexpr int64_t kQueueMaxJobs = 1 << 20;
/* Literals one queued launch may take, padding included: bounds the job matrix of wide sets. */
constexpr int64_t kQueueMaxLits = 1 << 24;
/* Device bytes a queued row needs besides its state: its sums of ops, props and decisions. */
constexpr int64_t kQueueRowBytes = 3 * sizeof(int64_t);
/* Device bytes the launches of one call of `n_sets` sets, the widest `width` literals, allocate
 * besides the rows: a launch takes at most min(n_sets, kQueueMaxJobs) jobs, each a flag and an
 * implied count, a job matrix of at most that many rows of `width` and of kQueueMaxLits
 * literals (one set, however wide), and the counter. Not kQueueMaxLits / width jobs: a block of
 * narrower sets is cut by its own width (check_on_queue), so it takes more. QueuedCall::begin
 * takes them off the memory budget, and the destructor frees them, so a call never pays for
 * another's. Keep in step with the reserves in QueuedCall::launch. */
constexpr int64_t queue_call_bytes(int64_t n_sets, int64_t width) {
    const int64_t w = width > 1 ? width : 1;
    int64_t jobs = n_sets < kQueueMaxJobs ? n_sets : kQueueMaxJobs;
    if (jobs < 1) jobs = 1;
    const int64_t cut = kQueueMaxLits > w ? kQueueMaxLits : w;
    const int64_t lits = jobs * w < cut ? jobs * w : cut;
    return lits * 4 + jobs * 5 + 16;
}
/* Device bytes of a call's marks (QueuedCall::launch_probes): one int32 per literal. */
constexpr int64_t probe_mark_bytes(int64_t num_vars) { return 8 * num_vars; }
/* Rows of a queue on a device whose library cannot say how many it runs at once (OpenCL). */
constexpr int32_t kQueueRowsUnknown = 4096;

class QueuedCall {
  public:
    explicit QueuedCall(gpap_engine *e) : e_(e) {}
    /* Ends the call begin started, whatever happened after it: frees the per-launch buffers, so
     * a later batch is sized as on a fresh engine, and leaves the engine as
     * gpap_engine_reset(e, R) leaves it, its kernel chosen for K = R by the normal rule. */
    ~QueuedCall();
    QueuedCall(const QueuedCall &) = delete;
    QueuedCall &operator=(const QueuedCall &) = delete;

    /* Start a call of `n_sets` sets, or decline it (engaged() stays false, nothing on the engine
     * changed), which sends the caller to
     * its chunk loop (every backend has one): the switch is off ($GPAP_QUEUE, or
     * $GPAP_CLEAN=0, since a queued row restores itself with CLEAN mode's restore), the
     * formula's own units conflict (no baseline to restore to), the engine's plug has no queue
     * kernel, or the call has no more sets than the queue has rows — every row would then take
     * one set, which is a chunk with more bookkeeping — unless the caller has no chunk loop
     * (`chunked` false, gpap_vivify), which runs on the queue however few its sets: `n_sets`
     * then sizes the launch buffers only. Otherwise the call is engaged on R rows,
     * all at the baseline. `first_block` is the sets the caller's chunk loop gives one launch,
     * `width` the literals of its widest set.
     * ROWS: `requested` if > 0 (a caller's pin; for a caller with no chunk loop, the rows its
     * sets can use, so the bound it reports is the work's), else all that fit: engine_batch() with this
     * call's launch buffers (queue_call_bytes) taken out of the budget, which bounds a pin too;
     * never more than the device runs at once (a row it is not running takes no job and only
     * costs memory; kQueueRowsUnknown where its library cannot say).
     * COPY: the packed words where packed_clean_rows does not cover the R rows; the bitmap
     * always, since no claim covers it (a CLEAN launch leaves it at its fixpoint). That one copy
     * per call is the price of keeping no second claim that every launch path would have to
     * drop.
     * KERNEL: a pin ($GPAP_KERNEL, gpap_engine_set_mode), else WAVE, for every formula: the
     * rows are counted in warps, and only a WAVE row fills one on both backends. Not the
     * dispatch rule, which chooses for a chunk; the call's end gives the engine that rule's
     * kernel back. */
    gpap_status begin(int32_t requested, int64_t n_sets, int64_t width, int64_t first_block,
                      int64_t fold_units = 0, bool marks = false, int64_t extra_bytes = 0,
                      bool chunked = true);
    /* Whether begin started a call: the caller then launches, else it runs its chunk loop.
     * Read only after begin returned GPAP_OK: one that failed part-way may read true over rows
     * it never set up, and its caller returns the error instead. */
    bool engaged() const { return rows_ > 0; }
    /* Why begin declined for lack of memory: the sizing's status, its message in `why`;
     * GPAP_OK when it did not. For a caller with no chunk path to fall back on (gpap_vivify),
     * which reports the refusal as gpap_check_sets would. */
    gpap_status memory_refusal(std::string *why) const {
        if (why) *why = refused_why_;
        return refused_;
    }
    /* Why begin declined for any other reason, in words naming the one cause that applied (a
     * switch, the formula, a kernel the plug lacks, too few sets); empty where it engaged or
     * the memory refused it. For a caller with no chunk path, which reports it. */
    const std::string &declined() const { return declined_; }
    /* Sets the next launch takes, with `seconds_left` of the call's deadline (infinity without
     * one): the block rule of queue_blocks.hpp, given `first_block`, the sets and seconds of
     * the last launch, the watchdog, and whether the call's launches stop themselves, which
     * then take the whole block. Results never depend on the sizes. */
    int64_t next_block(double seconds_left) const;
    /* What next_block gives the block rule: the call's first block, its last launch, the most
     * sets one launch may take, whether a watchdog bounds it and whether its launches stop. */
    QueueWork work() const;
    /* Whether the call's launches stop themselves at a deadline (issue 94): the device has a
     * clock (Device::clock_hz) and $GPAP_QUEUE_CLOCK is not 0. Then a launch takes no job once the
     * device's clock passes its deadline, the caller's or a watchdog's slice; otherwise a
     * deadline is checked by the caller between launches, which the block rule keeps short. */
    bool can_stop() const { return rows_ > 0 && stop_; }
    /* The jobs of one call, on the call's rows, timed for next_block: `n` jobs (<= max_jobs_) of
     * up to `L` literal INDICES each, row-major int32 with -1 padding; a caller keeps n * L
     * within kQueueMaxLits unless one set alone is wider. `seconds_left` is what is left of the
     * caller's deadline (+infinity for none). The jobs run from the first in as many launches
     * as the deadlines make (run_jobs), and `*done_out` (not NULL) is how many finished, a
     * prefix: `n` unless the caller's deadline stopped a launch. conflict_out (n,) is exact on
     * those `done` jobs; implied_out (n,), which may be NULL, is exact on those that did not
     * conflict; nothing is written past them. Every row is at the baseline after the call as
     * before it, so calls follow each other with no reset. */
    gpap_status launch(const int32_t *jobs, int64_t n, int32_t L, int8_t *conflict_out,
                       int32_t *implied_out, double seconds_left, int64_t *done_out);
    /* Fold proven units into the call's baseline between launches (gpap_probe_fixpoint). The
     * plain fixpoint kernel propagates `units` (literal indices, at most the `fold_units` begin
     * was given) on row 0 alone; row 0 becomes the baseline, as gpap_engine_recache_flush caches
     * it; the `rebase` kernel then moves every other row to it from the fold's trail. Afterwards
     * every row is at the new baseline, as after a launch, and `*fixed_out` holds the literals
     * the fold set true. `*conflict_out` = the units conflict at the root: the baseline is then
     * that state (flush_conflict set, as gpap_assume_units leaves it) and no claim covers the
     * rows, so the caller ends the call. Only where can_fold(). */
    gpap_status fold(const int32_t *units, int32_t n, std::vector<int32_t> *fixed_out,
                     bool *conflict_out);
    /* The call is engaged, begin reserved room for folds, and the plug has the rebase kernel. */
    bool can_fold() const;
    /* What the two kinds of row of one launch_probes did: [0] the rows that started every
     * probe from the baseline, [1] the rows that kept their state. */
    struct ProbeWork {
        int64_t ops[2] = {0, 0};     /* occurrence entries walked by propagation */
        int64_t run[2] = {0, 0};     /* probes propagated (a marked literal is not one) */
    };
    /* One launch of `n` width-1 probes (<= max_jobs_ literal INDICES, each free at the
     * baseline) on the probe kernel (bcp.py, _bcp_probe_kernel). verdict_out (n,) is exact:
     * 1 = the literal conflicts from the baseline; 0 = it does not, shown by a propagation;
     * 2 = it does not, shown by a mark. Which of 0 and 2 a literal gets depends on which row
     * came first, so a caller may count them and must not branch on them. The rows from
     * `keep_from` on keep their state from one probe to the next (0 = every row, the rows or
     * more = none; none under $GPAP_PACK=0), which changes the time and no verdict, and
     * `work`, which may be NULL, says what each kind of row walked. The call's marks hold for
     * its baseline: a fold moves both. `seconds_left` and `*done_out` as in `launch`: verdicts
     * are exact on the `done` literals that finished, and only those are written. Every row is
     * at the baseline after the call, as after `launch`. Only where can_mark(). */
    gpap_status launch_probes(const int32_t *lits, int64_t n, int32_t keep_from,
                              int8_t *verdict_out, double seconds_left, int64_t *done_out,
                              ProbeWork *work = nullptr);
    /* The call is engaged and begin was asked for marks, the engine's switch is on ($GPAP_MARKS)
     * and the plug has the probe kernel. */
    bool can_mark() const { return rows_ > 0 && mark_ver_ > 0; }
    /* One launch of `n` clauses (<= kQueueMaxJobs jobs of up to `L` literal INDICES each,
     * row-major int32 with -1 padding, n * L within kQueueMaxLits unless one clause alone is
     * wider) on the vivify kernel (bcp.py, _bcp_vivify_kernel). Each clause must be implied by
     * the formula. keep_out (n * L,) int8: 1 = the literal stays, 0 = it goes or is padding; the
     * walk is exact, so the flags depend only on each clause and the baseline. `assumed_out`,
     * which may be NULL, gets the literals the launch assumed added to it, which are the prefix
     * rule's tests. `stamp` > 0 goes on the clauses the launch used (FormulaState::clause_marks,
     * which must be ready); 0 marks nothing. `window` > 0 runs the windowed kernel
     * (_bcp_vivify_win_kernel: a base shared by each window's tests, two rows a program) where a
     * clause of the launch is longer than the window and there are two rows, else the plain walk;
     * the flags are the same. `window` < 0 runs the prefix rule (_bcp_vivify_prefix_kernel),
     * which is weaker. `seconds_left` and `*done_out` as in `launch`: the flags are written for
     * the `done` clauses that finished, a prefix. Every row is at the baseline after the launch,
     * as after `launch`. Only where can_vivify(). */
    gpap_status launch_vivify(const int32_t *jobs, int64_t n, int32_t L, int8_t *keep_out,
                              int64_t *assumed_out, int32_t window, int32_t stamp,
                              double seconds_left, int64_t *done_out);
    /* The call is engaged and the plug has the vivify kernel (both builds where the call's
     * launches stop themselves). */
    bool can_vivify() const;

  private:
    /* The launches of one `launch`, `launch_probes` or `launch_vivify` over `n` staged jobs:
     * `run(stop)` runs the call's kernel once, the build that stops at its header's deadline or
     * the plain one
     * (bcp.py, _claim). Each launch gets the earlier of `call_at`, the caller's deadline in host
     * seconds (+infinity for none), and, under a watchdog, its slice; where the call can stop
     * that deadline goes on the device's clock, the build that stops runs, and the counter comes
     * back as the prefix finished, and where it cannot, or no deadline applies, the header is
     * zero and the plain build runs every job.
     * A slice's stop is resumed from the prefix on the same staged jobs; the caller's ends the
     * call. Each launch's row sums are added into `sums` (three per row). */
    gpap_status run_jobs(int64_t n, double call_at, const std::function<gpap_status(bool)> &run,
                         std::vector<int64_t> *sums, int64_t *done_out);
    /* A stamp of the device clock (the "clock" kernel), taken before every launch with a
     * deadline: c0_ ticks at t0_, the host's seconds once it holds them. A deadline maps to
     * c0_ + (deadline - t0_) * hz_, which lands early by at most the stamp's latency. A stamp a
     * launch, not one a call: the device's clock runs on its own once set (`%globaltimer` from
     * the host's wall clock when the device was attached, and never moved after), so it drifts
     * from the host's steady clock, and a rate a little off adds up. Tied by a stamp, the two
     * part over one launch, a slice at most on a watchdog device, never over a call of many. */
    gpap_status stamp();

    gpap_engine *e_;
    int32_t rows_ = 0;
    gpap_status refused_ = GPAP_OK;  /* begin's sizing left no row (memory_refusal) */
    std::string refused_why_;
    std::string declined_;           /* any other reason begin declined (declined) */
    int64_t first_ = 1, last_ = 0;   /* the first block, and the sets the last launch took */
    /* The most sets a launch takes: kQueueMaxJobs, or fewer where the device limits one
     * buffer, so the job matrix of the call's widest sets stays one buffer under it. */
    int64_t max_jobs_ = kQueueMaxJobs;
    double took_ = 0.0;              /* seconds the last launch took */
    bool watchdog_ = false;          /* a watchdog bounds the call's launches (begin) */
    int64_t fold_units_ = 0;         /* the most units one fold may take (begin's sizing) */
    int32_t mark_ver_ = 0;           /* the version the marks hold for; 0 = the call has none */
    bool stop_ = false;              /* the call's launches stop themselves (begin, can_stop) */
    double slice_s_ = kQueueWatchdogSliceS;   /* a watchdog's launch length ($GPAP_QUEUE_SLICE) */
    double hz_ = 0.0;                /* the device clock's ticks a second */
    int64_t c0_ = 0;                 /* the last stamp (stamp): c0_ ticks at host second t0_ */
    double t0_ = 0.0;
};

/* Tuples one chunk of a probe sweep holds, which is also the queue's first block where time
 * matters (queue_blocks.hpp): the engine's per-row state plus the (batch, k) decision matrix only
 * the chunk loop allocates. One model, the shared one (probe.cpp). 0 when not even one tuple
 * fits, the message set. */
int32_t probe_batch(gpap_engine *e, int32_t k, int64_t n_tuples, int32_t requested);

/* A clause carries a packed word (per-row state) iff it has this many literals; shorter ones
 * are implication edges or flush-cache facts. The one definition. */
constexpr int32_t kMinLongLen = 3;
inline bool is_long_clause(int32_t n) { return n >= kMinLongLen; }
/* The most variables a formula has: a literal index (2N - 1) and the bitmap's word count
 * ((2N + 31) / 32) are int32 everywhere. */
constexpr int32_t kMaxVars = (INT32_MAX - 31) / 2;

/* THE PACKED WORD'S LAYOUT (docs/ENGINE.md §2), named by one number, the count field's bits:
 *   1..30  an int32 word: its low `shift` bits count a clause's literals not yet false and
 *          the other 32 - shift hold the sum of their indices. The kernels take the split as
 *          an argument, so every split runs the same binaries.
 *   32     an int64 word split 32|32, for a formula no int32 split holds.
 * The rule (packed_shift): the sum field is as wide as the value 2N needs and the count field
 * is the rest, so the split follows from the variable count alone and adding clauses never
 * moves it; the int64 word wherever the longest clause does not fit the count field that
 * leaves. */
constexpr int32_t kWideShift = 32;
inline bool packed_wide(int32_t shift) { return shift == kWideShift; }
/* int32 units per packed word. Every host array of words is int32 (an int64 word as its eight
 * bytes), and every size of one, on the host or the device, is in these units. */
inline int32_t packed_ints(int32_t shift) { return packed_wide(shift) ? 2 : 1; }
/* The longest clause a layout's count field holds. */
inline int32_t packed_max_len(int32_t shift) {
    return shift >= 31 ? INT32_MAX : (int32_t)((1u << shift) - 1u);
}
/* The layout tag in a kernel's key: fixpoint.p32.w1, sound_rows.p64, ... */
inline const char *packed_tag(int32_t shift) { return packed_wide(shift) ? "p64" : "p32"; }
/* The layout of a formula shape (formula.cpp): the rule's, or `pin` (gpap_engine_options'
 * force_shift; 0 = none) where the shape fits it, else GPAP_ERR_ENVELOPE with the message set.
 * THE owner of the rule and of its message. */
gpap_status packed_shift(int32_t num_vars, int32_t max_clause_len, int32_t pin, int32_t *out);
/* One packed word at `at`, as the device holds it: `count`, and `sum` cut to its field. */
inline void packed_put(int32_t *at, int32_t shift, uint32_t count, uint32_t sum) {
    if (packed_wide(shift)) {
        const uint64_t w = (uint64_t)count | ((uint64_t)sum << 32);
        std::memcpy(at, &w, sizeof w);
    } else {
        const uint32_t mask = (uint32_t)((1ull << (32 - shift)) - 1);
        *at = (int32_t)(count | ((sum & mask) << shift));
    }
}
/* The word at `at`, whole: an int32 word zero-extended. */
inline int64_t packed_get(const int32_t *at, int32_t shift) {
    if (!packed_wide(shift)) return (int64_t)(uint32_t)*at;
    int64_t w;
    std::memcpy(&w, at, sizeof w);
    return w;
}
/* Its count field. */
inline uint32_t packed_count(const int32_t *at, int32_t shift) {
    const uint64_t w = (uint64_t)packed_get(at, shift);
    return (uint32_t)(w & ((1ull << shift) - 1));
}

}  // namespace gpap

/* Host-side formula: built once, uploaded by the engine. Clauses are SEGREGATED BY LENGTH —
 * only length >= 3 ("long") clauses carry a packed word and per-row state:
 *   len == 0  ->  has_empty_clause (dropped from M)
 *   len == 1  ->  unit_lits only, no occ entry: the construction flush asserts them into the
 *                 baseline bitmap, which detects any later ~u push
 *   len == 2  ->  IMPLICATION EDGES: two occ entries payloading THE OTHER LITERAL, one bitmap
 *                 push and zero per-row state (bin_pairs keeps them for readout and soundness)
 *   len >= 3  ->  re-indexed 0..num_long-1: packed word + occ entries payloading that index
 * Binary entries come FIRST in each occ[l] segment (occ_mid[l] splits them) and both sub-ranges
 * stay clause-ascending; clause_sizes / lit_sum keep all M clauses in input order. */
struct gpap_formula {
    int32_t num_vars = 0;
    /* M = all kept clauses; num_bin = length-2 (edges), num_long = length>=3; total_lits sums
       the kept clause lengths (occ has fewer entries: units contribute none). */
    int32_t num_clauses = 0;
    int32_t num_bin = 0;
    int32_t num_long = 0;
    int32_t max_clause_len = 0;
    int32_t shift = 0;
    int32_t has_empty_clause = 0;
    int64_t total_lits = 0;
    std::vector<int32_t> occ_offsets;  /* (2N+1) CSR: occ[l] = entries where ~l appears;
                                          occ_mid = (2N) end of its binary prefix */
    std::vector<int32_t> occ_mid;
    /* payload, ascending within each kind: below occ_mid[l] the OTHER LITERAL's 2N index ORed
       with GPAP_OCC_BIN_TAG (the sign bit), above it the untagged long clause index. */
    std::vector<int32_t> occ_clauses;
    /* (M) in original order: clause lengths and literal-index sums exact mod 2^32. packed_init
       is (num_long) words of packed_ints(shift) int32 each, packed_put(size, sum), int32 or
       int64 by the shift; bin_pairs (2*num_bin) sorted pairs. */
    std::vector<int32_t> clause_sizes;
    std::vector<int32_t> lit_sum;
    std::vector<int32_t> packed_init;
    std::vector<int32_t> bin_pairs;
    /* (M) The clause -> per-kind slot map: >= 0 the long/packed list, < 0 the value -(p+1) into
     * the merged pair list [binaries..., units-as-(u,u)...]. Consumers index it, never re-walk. */
    std::vector<int32_t> sat_src;
    std::vector<int32_t> unit_lits;    /* the formula's own units, as literal indices; support
                                          is 0-based vars from `c ind` lines (may be empty) */
    std::vector<int32_t> support;
};

namespace gpap {
/* Build the num_long packed init words for `shift` (packed_put of each long clause's size and
 * literal sum), in the dense re-index the occ payloads use. */
inline void pack_long_init(const gpap_formula *f, int32_t shift, std::vector<int32_t> &out);
}  // namespace gpap

namespace gpap {

/* The device an engine runs on: the plug, the library it came from and the ordinal. Counted
 * (std::shared_ptr): every FormulaState and engine on it holds a reference, so the plug outlives
 * every buffer allocated through it, whatever order they are freed in. One per engine today
 * (gpap_engine_create opens it): "one plug per engine" is unchanged. */
struct Device {
    std::unique_ptr<Gpu> gpu;
    const GpuDriver *driver = nullptr;          /* the library `gpu` was opened from */
    int ordinal = 0;
    /* The ledger account every holder on this device counts on (memory.hpp); none on a host's
     * plug, whose host keeps the count. */
    MemAccount *account = nullptr;
    GpuMemory::Source mem_source = GpuMemory::TOTAL;   /* what the plug's `free` is */
    /* A watchdog kills the device's long kernels (GpuDriver::kernel_timeout), asked once when
     * the engine opens the device: the driver does not cache it, and a queued call is short.
     * Until asked, the safe answer: a device never asked keeps short launches. */
    bool kernel_watchdog = true;
    /* Ticks a second of the clock the device's queued launches stop at, as device_clock_hz
     * found it when the engine opened the device (gpap_engine_clock_hz); 0 = none, and then no
     * queued launch stops early. */
    double clock_hz = 0.0;
    int64_t max_buffer = 0;            /* the plug's one-buffer limit (GpuMemory); 0: none */
    /* Rows of `row_bytes` one buffer holds under that limit (INT64_MAX where there is none): the
     * bound on every buffer kept whole that a call cuts to fit (readout slices, the queue's job
     * blocks). 0 when one row is already past it. */
    int64_t rows_in_one_buffer(int64_t row_bytes) const {
        return max_buffer > 0 ? max_buffer / std::max<int64_t>(row_bytes, 1) : INT64_MAX;
    }
};

/* What a formula puts on the device, and its host side: the occurrence lists, the baseline
 * after the unit flush, the soundness pairs and the record of its clauses. Counted
 * (std::shared_ptr), and its device side is
 * NEVER WRITTEN ONCE AN ENGINE RUNS ON IT, except its baseline by gpap_assume_units,
 * gpap_engine_recache_flush and a fixpoint's fold (QueuedCall::fold), and its clauses' marks,
 * which no propagation reads, by a vivify call that marks; each touches only the
 * engine that owns it: a change of its clauses (change_formula, engine.cpp)
 * builds a new one beside it and swaps. Its buffers go on its own holder, under the same device
 * account as its engine's, so a formula is counted once, whoever runs on it. */
struct FormulaState {
    /* Declared first, so it is destroyed last: a buffer below frees itself through its plug. */
    std::shared_ptr<Device> dev;
    MemHolder mem;                     /* declared before every buffer, which uncounts itself here */

    int32_t num_vars = 0, num_clauses = 0, nw = 0;
    int32_t shift = 0;                 /* the packed word's layout (packed_shift): f->shift, or
                                          the force_shift pin. Every launch that reads a word
                                          passes it as the kernel's last argument */
    int32_t pw() const { return packed_ints(shift); }              /* int32 per packed word */
    std::string tag() const { return packed_tag(shift); }          /* in its kernels' keys */
    int32_t num_long = 0;              /* packed-word (state) clauses; num_clauses stays TOTAL,
                                          n_pairs = soundness pairs (binaries + units as (u,u)) */
    int32_t n_pairs = 0;
    int has_empty_clause = 0;
    int flush_conflict = 0;
    int flush_ready = 0;      /* the post-units cache is built (not packed_flushed.ptr) */

    /* FORMULA buffers: the occurrence CSR, the packed initial words (read by the first flush
     * only), the baseline the flush leaves, and the (2*n_pairs) soundness pairs sound_rows'
     * binary/unit pass reads. */
    FormulaBuf occ_off, occ_mid, occ_cls, packed_init, packed_flushed, abits_flushed;
    FormulaBuf pair_check;
    /* Each long clause's mark (gpap_engine_clause_marks), an int32 at its packed word's index.
     * None until a vivify call marks (formula_marks_ready), and then every clause's, carried
     * through a change of the formula. */
    FormulaBuf clause_marks;

    /* The clauses, on the host. A change hands the record from the old state to the new one, last
     * of all, so there it is NULL until then. */
    std::unique_ptr<HostClauses> clauses;

    FormulaState() = default;
    FormulaState(const FormulaState &) = delete;
    FormulaState &operator=(const FormulaState &) = delete;
    /* Makes the device current first: the buffers free themselves on it. */
    ~FormulaState();
};

/* The fold's rewrite of the queued rows (bcp.py, _bcp_rebase_kernel) copies words and reads no
 * split: one build per word type. */
inline std::string rebase_key(const FormulaState &F) { return "rebase." + F.tag(); }

/* Upload `f` as a new FormulaState on `dev`, its packed words in the split `shift` (f->shift,
 * or a pin, which must fit f), counted on its own holder under the device's account. In this
 * order: the occurrence CSR, the packed initial words when `with_init`, the soundness pairs.
 * The baseline is not built: the caller flushes (build_flush_cache) or carries one over
 * (formula_change_build). Nor is the host's record (FormulaState::clauses). */
gpap_status formula_state_upload(const std::shared_ptr<Device> &dev, const gpap_formula *f,
                                 int32_t shift, bool with_init,
                                 std::shared_ptr<FormulaState> *out);

/* A change of an engine's clauses (some go, some come, or both) for gpap_engine_add_clauses,
 * gpap_engine_update_clauses and gpap_vivify's `replace`: checked and worked out on the host
 * against the old state (formula_change_plan), then built beside it (formula_change_build). The
 * old state is read, never written. */
struct FormulaChange {
    /* The clauses to remove, by position, ascending, and their places, by kind (HostClauses). */
    std::vector<int32_t> gone, gone_long, gone_bin, gone_unit;
    /* The new clauses, empty ones left out: their lengths and their literals (indices), each
     * clause its distinct ones in the order given. */
    std::vector<int32_t> lens, lits;
    bool has_empty_clause = false;     /* one of the new ones was empty */
    int32_t new_long = 0;              /* how many of the new ones carry a word */
    /* What the new clauses are under the old baseline, which stays a fixpoint of the clauses that
     * stay, so that removing one needs no propagation: their packed words (count and sum of the
     * literals it has not falsified, as the kernels keep them), the literals they force, and
     * whether one is false. */
    std::vector<int32_t> words;
    std::vector<int32_t> forced;
    bool conflict = false;
    /* Where the new clauses stand for old ones: the place of the one whose mark each new long
     * clause takes. Empty: a new clause has no mark (0). */
    std::vector<int32_t> mark_of;
    std::shared_ptr<FormulaState> state;   /* set by formula_change_build */
};
/* Check the ids to remove and the new clauses, and work out the change; writes nothing on the
 * device, and on the host leaves the clauses as they are: it takes room, and may move the literals
 * of those the engine was created with (HostClauses::make_room). `what` names the entry point in a
 * refusal. Each new clause is taken as the builder takes one: the set of its literals, an empty one
 * flagged. GPAP_ERR_ARG for an id no clause has or one listed twice, and for a bad
 * literal or length; GPAP_ERR_ENVELOPE for a clause longer than the state's packed word counts.
 * With `in_place` new clause i stands for the clause remove[i] (as many of each, none empty) and
 * takes its mark; without, a new clause's mark is 0. */
gpap_status formula_change_plan(const FormulaState &old, const char *what, const int64_t *remove,
                                int32_t n_remove, const int32_t *flat_lits,
                                const int32_t *clause_lens, int32_t n_add, bool in_place,
                                FormulaChange *g);

/* How a changed formula's device arrays are made ($GPAP_SPLICE, read when an engine is created).
 * Both ways give the same arrays, item for item. */
enum class Splice {
    ON,       /* the device makes them from the old ones and the change (formula_change_splice),
                 and where it cannot (a plug without the kernels, no room for the change's own
                 upload), the host does */
    OFF,      /* 0: the host builds the formula again and uploads it (formula_change_rebuild) */
    CHECK     /* check: both, and the call fails where an array differs. For tests. */
};
/* Build the planned formula as a new state on old's device, its baseline and marks included; a
 * transient is counted on `mem`, the engine's holder. On failure nothing of it is left. The
 * caller makes the device current. */
gpap_status formula_change_build(const FormulaState &old, Splice how, MemHolder &mem,
                                 FormulaChange *g);
/* The two ways, for formula_change_build. splice.cpp has the first. */
bool can_splice(const Gpu &gpu);
gpap_status formula_change_splice(const FormulaState &old, MemHolder &mem, FormulaChange *g);
gpap_status formula_change_rebuild(const FormulaState &old, FormulaChange *g);
/* A state for the changed formula on old's device: its counts and flags set, no buffer yet. */
std::shared_ptr<FormulaState> formula_changed_state(const FormulaState &old,
                                                    const FormulaChange &g);

/* Find the clauses with the `n` ids a caller named: their positions, in the caller's order. An id
 * no clause has is refused, and so is one listed twice. */
gpap_status formula_find_ids(const FormulaState &F, const char *what, const int64_t *ids,
                             int64_t n, std::vector<int32_t> *at);
/* The occurrence lists on the host (num_vars, num_long and the lists of a gpap_formula, nothing
 * else): the ones the engine was created on, or, once the host has let those go
 * (HostClauses::lists), read back from the device into `*read`, which then holds them. */
gpap_status formula_host_lists(const FormulaState &F, std::unique_ptr<gpap_formula> *read,
                               const gpap_formula **out);
/* Device bytes formula_marks_ready will take: 0 once the marks exist. */
int64_t formula_marks_bytes(const FormulaState &F);
/* The marks, all 0 where no call has marked yet. A queued call counts formula_marks_bytes in its
 * sizing and calls this after begin, whose refit makes the room. */
gpap_status formula_marks_ready(FormulaState &F);

}  // namespace gpap

/* One row selection (gpap_select_complete): a device row mask plus, lazily, the ascending
 * selected-row indices readout kernels index through. */
struct Selection {
    gpap::DevBuf mask;                 /* (K,) int8; rows is (count,) int32 ascending and
                                          host_rows the same list host-side */
    gpap::DevBuf rows;
    std::vector<int32_t> host_rows;
    int32_t count = 0;
    bool rows_valid = false;
    /* Has anything actually SELECTED into this slot since the last reset? reserve() does not
     * zero the mask, so an unselected slot would compact garbage into arbitrary rows. */
    bool selected = false;
};

struct gpap_engine {
    int32_t K = 0, trail_cap = 0;
    /* Moved by change_formula (engine.cpp) only, the one change of the formula's shape: a sampler
     * records it and refuses to run once it has moved (its K and buffers are the old shape's). */
    int64_t formula_version = 0;
    /* mode is always RESOLVED; env_mode is $GPAP_KERNEL read once (AUTO = unset); auto_mode = 1
       re-resolves mode on every reset(K). */
    gpap_mode mode = GPAP_MODE_SCALAR;
    gpap_mode env_mode = GPAP_MODE_AUTO;
    int auto_mode = 0;
    int vscan = 1;
    int64_t launches = 0;

    /* CLEAN-mode: leading rows KNOWN equal to packed_flushed. Raised by a full reset or a
     * queued call's copy, preserved by a completed CLEAN apply or queued launch, else zeroed.
     * The only claim: the bitmap has none, and a queued call copies it at its start. */
    int32_t packed_clean_rows = 0;
    /* 1 = packed and abits describe DIFFERENT states (a CLEAN launch restored packed while
     * abits kept the fixpoint); recache_flush refuses on it, reset clears it. */
    int abits_diverged = 0;
    int64_t resets_full = 0, resets_lite = 0;
    int clean_enabled = 1;   /* GPAP_CLEAN=0 kills the lite path (A/B lever + escape hatch) */

    /* The queue. queue_enabled is $GPAP_QUEUE (0 = chunks only); queue_mode is the kernel of
     * the last queued launch (AUTO: none yet), since the engine's own goes back to the dispatch
     * rule's when a queued call ends. */
    int queue_enabled = 1;
    /* The fixpoint's probes: $GPAP_MARKS=0 runs them as plain queued jobs, $GPAP_PACK=0 starts
     * every probe from the baseline. Either changes the time and no result: levers for A/Bs. */
    int marks_enabled = 1, pack_enabled = 1;
    gpap::Splice splice = gpap::Splice::ON;      /* how a change of the clauses is built */
    /* Set while a QueuedCall holds the rows (begin to its end): reset, apply, trajectory,
     * recache_flush, set_mode and another queued call are refused until it is cleared. */
    int queued_call = 0;
    int64_t queue_launches = 0, queue_jobs = 0;
    gpap_mode queue_mode = GPAP_MODE_AUTO;
    /* The queued launches' work, summed on the host from each row's sums and added to the
     * device accumulators by gpap_counters_get. */
    int64_t host_ops = 0, host_props = 0, host_decs = 0;

    /* The device, declared before the formula and every DevBuf so it is destroyed after them:
     * a buffer frees itself through its plug. `gpu` is the plug every call goes through, the
     * device's own: it never changes for the engine's life. */
    std::shared_ptr<gpap::Device> dev;
    gpap::Gpu *gpu = nullptr;
    /* The formula the rows run on (gpap_internal.hpp, FormulaState). Declared after `dev` and
     * before this engine's buffers: it outlives them and goes before the device. */
    std::shared_ptr<gpap::FormulaState> fs;
    /* What this engine's own buffers are counted on (memory.hpp). Declared before every DevBuf:
     * a buffer uncounts itself here when it frees. The formula's are on fs->mem. */
    gpap::MemHolder mem;
    gpap_bound bound = GPAP_BOUND_NONE;         /* what set the last batch (engine_batch) */
    /* A sizing found no room beside the row buffers a smaller batch would keep, so the next
     * reset gives them back (ensure_state's `fit`) even under the default budget. Each sizing
     * sets it afresh (engine_batch), the reset that refits clears it, and a queue that declines
     * puts back what its call's chunk sizing left. */
    bool refit_next = false;
    /* Why the last engine_batch returned 0: GPAP_ERR_MEMORY when no row fits, or the status of
     * the memory query or the limit that failed. A caller returns it, so a driver error or a
     * malformed limit is not reported as memory. */
    gpap_status sizing_status = GPAP_OK;

    /* per-chunk row state */
    gpap::DevBuf packed, abits, active, conflict, trail;
    gpap::DevBuf nprops, nops, ndecs, nrounds;
    gpap::FormulaBuf acc_ops, acc_props, acc_decs;   /* int64 accumulators, no host sync */
    /* one queued launch: the jobs, the shared counter, a flag and an implied count per job,
       three int64 sums per row; and a fold's units (QueuedCall::fold). Released when a queued
       call ends (~QueuedCall). */
    gpap::DevBuf queue_dec, queue_next, queue_conf, queue_impl, queue_sums, fold_dec;
    /* a vivify launch's keep flags, one int8 per job literal (QueuedCall::launch_vivify).
       Released with the buffers above. */
    gpap::DevBuf queue_keep;
    /* a queued call's marks (QueuedCall::launch_probes): an int32 per literal, shared by the
       rows. Released with the buffers above. */
    gpap::DevBuf probe_marks;

    gpap::FormulaBuf scratch_i32;       /* scratch: small results (counts) */
    gpap::DevBuf staging_a, staging_b;  /* staging: uploads and readout buffers */
    std::vector<gpap::FormulaBuf *> pair_masks;
    Selection slots[GPAP_SLOTS];

    ~gpap_engine();
};

/* One sweep's conflicting tuples (probe.cpp) or a fixpoint's failed literals (fixpoint.cpp).
 * Opaque to callers; freed with gpap_probe_free. */
struct gpap_probe {
    std::vector<int32_t> conflicts;   /* (n, k) row-major DIMACS literals */
    int32_t k = 0;
    gpap_probe_stats stats{};
    gpap_fixpoint_stats fixpoint{};   /* zeros unless gpap_probe_fixpoint made it */
};

namespace gpap {
inline void pack_long_init(const gpap_formula *f, int32_t shift, std::vector<int32_t> &out) {
    const size_t pw = (size_t)packed_ints(shift);
    out.assign((size_t)f->num_long * pw, 0);
    size_t j = 0;
    for (int32_t c = 0; c < f->num_clauses; ++c) {
        const int32_t n = f->clause_sizes[(size_t)c];
        if (!is_long_clause(n)) continue;
        packed_put(out.data() + j, shift, (uint32_t)n, (uint32_t)f->lit_sum[(size_t)c]);
        j += pw;
    }
}
}  // namespace gpap

#endif /* GPAP_INTERNAL_HPP */
