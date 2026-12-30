/* The K-parallel packed BCP engine: state ownership, kernel launches, readout. The only
 * implementation — the Python engine is a facade over it — and all row state is owned here
 * (docs/findings/CPP_BACKEND_FINDINGS.md). State layout, where M_long counts clauses of length
 * >= 3 (binary clauses are implication edges in the occ list with no per-row state, units live
 * in the flush cache — see formula.cpp):
 *   packed  (K, M_long) words, int32 or int64 (pw() int32 each)  low SHIFT bits = sat_count,
 *                       high bits = modular literal sum
 *   abits   (K, NW)     int32  bit l = literal l is TRUE (l and l^1 share a word)
 *   active / conflict (K,) int8
 * The post-units-flush state is computed once at construction and broadcast-restored by
 * reset(K) — no per-chunk unit flush. */
#include "gpap_internal.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using gpap::buf;
using gpap::DevBuf;
using gpap::i32;
using gpap::i64;
using gpap::set_error;

namespace {

constexpr size_t kReadoutSliceBytes = 256u << 20;   /* bound a (rows, 2N) readout transient */
/* The bytes of the largest of the smallest slices any readout of rows at most 2N bytes takes
 * (readout_floor_rows): 32 rows of 2N while they fit kReadoutSliceBytes, then that slice, then
 * four rows of 2N. Every sizing sets it aside (exact_terms). */
int64_t readout_reserve(int64_t num_vars) {
    const int64_t n = std::max<int64_t>(num_vars, 0);
    return std::min<int64_t>(64 * n, std::max<int64_t>((int64_t)kReadoutSliceBytes, 8 * n));
}

/* A kernel's key names its family, the packed word's layout (FormulaState::tag) and the
 * propagate: fixpoint.p32.w1. Every kernel that reads a word takes the layout's shift as its
 * last argument (bcp.py, _fields). */
std::string fixpoint_key(const char *kernel, const gpap::FormulaState &F, int wave) {
    return std::string(kernel) + "." + F.tag() + ".w" + std::to_string(wave);
}

/* The kernel choice for K rows: an explicit $GPAP_KERNEL pin first, else the dispatch rule.
 * gpap_engine_reset and gpap_engine_set_mode(AUTO) both call it. */
gpap_mode resolve_mode(gpap_engine *e, int32_t K) {
    if (e->env_mode != GPAP_MODE_AUTO) return e->env_mode;
    return gpap::dispatch_mode(e, K);
}

/* VSCAN is read only under `WAVE and not SOFT`, so the other pairs compile once at v0 — asking
 * for v1 there asks for an unshipped cubin. Mirrors build_kernels.vscan_is_read. */
std::string traj_key(const gpap::FormulaState &F, int wave, int vscan, int soft) {
    const int v = (wave && !soft) ? (vscan ? 1 : 0) : 0;
    return "trajectory." + F.tag() + ".w" + std::to_string(wave) + ".v" +
           std::to_string(v) + ".f" + std::to_string(soft);
}

/* Accumulate one (K,) int32 per-launch counter into its int64 device accumulator (no sync). */
gpap_status accumulate(gpap_engine *e, DevBuf &src, DevBuf &acc, int32_t n) {
    return e->gpu->run("sum_i32_acc", 1, 1, {buf(src), i32(n), buf(acc)});
}

gpap_status fill_flags(gpap_engine *e, DevBuf &flags, int32_t value, int32_t n) {
    return e->gpu->run("fill_i8", n, 1, {buf(flags), i32(value), i32(n)});
}

/* A row of the engine's state, by the one model (calibrate.cpp). */
int64_t engine_row_bytes(const gpap_engine *e) {
    return gpap_row_bytes(e->fs->num_long, e->fs->num_vars, e->fs->shift, e->trail_cap);
}

gpap_status broadcast_rows(gpap_engine *e, DevBuf &dst, DevBuf &src, int32_t n_cols, int32_t K) {
    if (n_cols <= 0 || K <= 0) return GPAP_OK;   /* num_long == 0 is legal (pure <=2-CNF) */
    return e->gpu->run("bcast_rows", K, n_cols, {buf(dst), buf(src), i32(n_cols)});
}

/* Upload `n` bytes into a scratch buffer, growing it as needed. */
gpap_status stage(gpap_engine *e, DevBuf &dst, const void *host, size_t n) {
    GPAP_TRY(dst.reserve(e->mem, n));
    if (n) GPAP_TRY(e->gpu->upload(dst.ptr, host, n));
    return GPAP_OK;
}

/* Materialize the ascending row indices of a selection (host + device). */
gpap_status ensure_rows(gpap_engine *e, int32_t slot) {
    Selection &s = e->slots[slot];
    if (s.rows_valid) return GPAP_OK;
    if (!s.selected) {           /* never selected into since the reset: EMPTY, not the mask's
                                    uninitialized bytes compacted into rows */
        s.host_rows.clear();
        s.count = 0;
        s.rows_valid = true;
        return GPAP_OK;
    }
    std::vector<int8_t> mask((size_t)e->K);
    if (e->K) GPAP_TRY(e->gpu->download(mask.data(), s.mask.ptr, 0, (size_t)e->K));
    s.host_rows.clear();
    s.host_rows.reserve((size_t)s.count);
    for (int32_t i = 0; i < e->K; ++i)
        if (mask[(size_t)i]) s.host_rows.push_back(i);
    s.count = (int32_t)s.host_rows.size();
    GPAP_TRY(stage(e, s.rows, s.host_rows.data(), s.host_rows.size() * sizeof(int32_t)));
    s.rows_valid = true;
    return GPAP_OK;
}

gpap_status use_ctx(gpap_engine *e) { return e->gpu->make_current(); }

/* A queued call's launches put every row back to the baseline it copied at begin, so until it
 * ends nothing else may change the rows or the kernel: each such entry point refuses by name. */
gpap_status refuse_while_queued(const gpap_engine *e, const char *what) {
    if (!e->queued_call) return GPAP_OK;
    set_error("%s: a queued call holds the engine's rows (gpap::QueuedCall); nothing may change "
              "them or the kernel until it ends", what);
    return GPAP_ERR_ARG;
}

}  // namespace

gpap_engine::~gpap_engine() {
    if (gpu) gpu->make_current();      /* the buffers below free themselves on this device */
    for (auto *b : pair_masks) delete b;
    pair_masks.clear();
}

static gpap_status build_flush_cache(gpap_engine *e, const gpap_formula *f) {
    /* One K=1 fixpoint launch over the formula's own units, cached and broadcast-restored by
     * every reset(K); contradictory units conflict the flush itself. It runs on the engine's own
     * row 0, and the baseline it leaves goes on the formula's holder. */
    gpap::FormulaState &F = *e->fs;
    GPAP_TRY(gpap_engine_reset(e, 1));
    GPAP_TRY(broadcast_rows(e, e->packed, F.packed_init, F.num_long * F.pw(), 1));
    GPAP_TRY(e->abits.zero());
    GPAP_TRY(fill_flags(e, e->active, F.has_empty_clause ? 0 : 1, 1));
    GPAP_TRY(fill_flags(e, e->conflict, F.has_empty_clause ? 1 : 0, 1));

    if (!F.has_empty_clause && !f->unit_lits.empty()) {
        GPAP_TRY(gpap_engine_apply(e, f->unit_lits.data(), (int32_t)f->unit_lits.size()));
    }
    gpap::Gpu *g = e->gpu;
    if (F.num_long) {
        GPAP_TRY(F.packed_flushed.reserve(F.mem, (size_t)F.num_long * F.pw() * sizeof(int32_t)));
        GPAP_TRY(g->copy(F.packed_flushed.ptr, e->packed.ptr,
                         (size_t)F.num_long * F.pw() * sizeof(int32_t)));
    }
    GPAP_TRY(F.abits_flushed.reserve(F.mem, (size_t)F.nw * sizeof(int32_t)));
    GPAP_TRY(g->copy(F.abits_flushed.ptr, e->abits.ptr, (size_t)F.nw * sizeof(int32_t)));
    int8_t conflict0 = 0;
    GPAP_TRY(g->download(&conflict0, e->conflict.ptr, 0, 1));
    F.flush_conflict = conflict0 ? 1 : 0;
    F.flush_ready = 1;

    gpap_counters_reset(e);
    return GPAP_OK;
}

/* All-zero, exactly what `gpap_engine_options o = {0}` gets: the header calls both
 * spellings "the defaults" and they must not differ. */
static gpap_engine_options options_or_defaults(const gpap_engine_options *opts) {
    const gpap_engine_options defaults = {0, GPAP_MODE_AUTO, 0, 0};
    return opts ? *opts : defaults;
}

/* An engine on device `g`, before it holds a buffer: one plug per engine. `driver` is the GPU
 * library `g` came from, or NULL for a host's plug (gpap::engine_create_on), which has no ledger
 * account (its host counts that memory) and is asked about its device itself. */
static gpap_engine *engine_on(std::unique_ptr<gpap::Gpu> g, const gpap::GpuDriver *driver,
                              int device) {
    gpap::Gpu *raw = g.get();
    /* Before the engine holds a buffer: the check's own goes round the ledger. A host's plug is
     * checked per engine, and only when it states a clock, on its own device. */
    double clock_hz = 0.0;
    if (driver)
        clock_hz = gpap::device_clock_hz(driver, device, raw);
    else if (raw->stated_clock_hz() > 0.0 && raw->make_current() == GPAP_OK)
        clock_hz = gpap::check_clock_hz(raw);
    gpap_engine *e = new gpap_engine();
    e->dev = std::make_shared<gpap::Device>();
    e->dev->gpu = std::move(g);
    e->dev->driver = driver;
    e->dev->ordinal = device;
    e->dev->kernel_watchdog = driver ? driver->kernel_timeout(device) : raw->kernel_timeout();
    e->dev->clock_hz = clock_hz;
    e->dev->account = driver ? gpap::mem_account(driver, device) : nullptr;
    e->gpu = raw;
    e->mem.gpu = raw;
    e->mem.account = e->dev->account;
    return e;
}

/* Everything an engine needs once its device is open: the formula's state on it. Shared by the
 * two ways in, gpap_engine_create and gpap::engine_create_on. */
static gpap_status engine_init(gpap_engine *e, const gpap_formula *f,
                               const gpap_engine_options &o) {
    gpap::Gpu *g = e->gpu;
    gpap_status st = GPAP_OK;
    do {
        /* The device's total first: a limit given as a share of it applies from the first
         * buffer, which is this formula's. */
        gpap::GpuMemory m;
        st = use_ctx(e);
        if (st == GPAP_OK) st = g->memory(&m);
        if (st != GPAP_OK) break;
        gpap::mem_note_total(e->dev->account, m.total);
        e->dev->mem_source = m.source;
        e->dev->max_buffer = m.max_buffer;

        /* The packed word's layout: the formula's own, or a pin that must still hold it. A
         * pin is the option's, else $GPAP_SHIFT's: read in the core so it reaches every
         * consumer, for an A/B. It can change speed and memory, never results. */
        int32_t pin = o.force_shift;
        if (const char *se = pin ? nullptr : std::getenv("GPAP_SHIFT"); se && *se) {
            char *end = nullptr;
            const long v = std::strtol(se, &end, 10);
            if (*end || v < 1 || v > gpap::kWideShift) {
                set_error("GPAP_SHIFT='%s' is not a packed layout: 1..30 pins an int32 split, "
                          "%d the int64 word", se, gpap::kWideShift);
                st = GPAP_ERR_ARG;
                break;
            }
            pin = (int32_t)v;
        }
        int32_t shift = 0;
        st = gpap::packed_shift(f->num_vars, f->max_clause_len, pin, &shift);
        if (st != GPAP_OK) break;
        /* A plug may lack the int64 word's kernels (a host plug that compiles bcp.cl once, a
         * device whose compiler refuses them): said here, by name, not at a launch. Asking is
         * also what has the OpenCL plug compile them now, outside any call's deadline; a plug
         * that has a reason for its "no" leaves it as the last error (Gpu::has_kernel). */
        const std::string need = std::string("fixpoint.") + gpap::packed_tag(shift) + ".w0";
        set_error("%s", "");
        if (!e->gpu->has_kernel(need.c_str())) {
            const std::string why = gpap::get_error();
            set_error("the %s backend has no kernel for this formula's packed word (%s)%s%s%s",
                      e->gpu->backend(), need.c_str(),
                      gpap::packed_wide(shift) ? ": the formula needs the int64 word "
                                                 "(gpap_packed_shift), which this device or plug "
                                                 "does not compile" : "",
                      why.empty() ? "" : ". ", why.c_str());
            st = GPAP_ERR_KERNEL;
            break;
        }
        /* AUTO is an input value only: reset(K) re-resolves `mode` before any launch. */
        e->auto_mode = (o.mode == GPAP_MODE_AUTO) ? 1 : 0;
        e->mode = e->auto_mode ? GPAP_MODE_SCALAR : o.mode;
        /* 0 = default, 1 = on, -1 = off; the zero must mean the default, or `{0}` loses it. */
        e->vscan = o.vscan < 0 ? 0 : 1;
        const char *ce = std::getenv("GPAP_CLEAN");
        e->clean_enabled = (ce && ce[0] == '0') ? 0 : 1;
        /* GPAP_QUEUE=0 keeps every sweep in chunks, one set per row per launch: the sweep as
         * it ran before the queue, for A/Bs (QueuedCall::begin). */
        const char *qe = std::getenv("GPAP_QUEUE");
        e->queue_enabled = (qe && qe[0] == '0') ? 0 : 1;
        /* GPAP_MARKS=0 and GPAP_PACK=0: the fixpoint's probes without marks, and without kept
         * states, for A/Bs (QueuedCall::launch_probes). */
        const char *me = std::getenv("GPAP_MARKS");
        e->marks_enabled = (me && me[0] == '0') ? 0 : 1;
        const char *pe = std::getenv("GPAP_PACK");
        e->pack_enabled = (pe && pe[0] == '0') ? 0 : 1;
        /* GPAP_SPLICE=0 has the host build a changed formula again and upload it, for A/Bs;
         * =check does both and compares (gpap::Splice). */
        const char *sp = std::getenv("GPAP_SPLICE");
        e->splice = (sp && std::strcmp(sp, "0") == 0)       ? gpap::Splice::OFF
                    : (sp && std::strcmp(sp, "check") == 0) ? gpap::Splice::CHECK
                                                            : gpap::Splice::ON;
        /* GPAP_KERNEL=scalar|wave forces the propagate kernel for an A/B. Read in the core so it
         * reaches every consumer, and applied where AUTO resolves, so an explicit pin wins. */
        const char *ke = std::getenv("GPAP_KERNEL");
        e->env_mode = (ke && std::strcmp(ke, "scalar") == 0)  ? GPAP_MODE_SCALAR
                      : (ke && std::strcmp(ke, "wave") == 0)  ? GPAP_MODE_WAVE
                                                              : GPAP_MODE_AUTO;
        e->trail_cap = gpap_trail_cap(f->num_vars);   /* THE rule, in calibrate.cpp */

        /* The formula first, then the engine's counters and scratch, then the flush on the
         * engine's row 0: the order every engine has allocated in, so the batch is unchanged. */
        st = gpap::formula_state_upload(e->dev, f, shift, /*with_init=*/true, &e->fs);
        if (st != GPAP_OK) break;
        st = gpap::guard_entry("gpap_engine_create", [&] {     /* its clauses, on the host */
            e->fs->clauses.reset(new gpap::HostClauses(*f));
            return GPAP_OK;
        });
        if (st != GPAP_OK) break;
        st = e->acc_ops.reserve(e->mem, 8);
        if (st == GPAP_OK) st = e->acc_props.reserve(e->mem, 8);
        if (st == GPAP_OK) st = e->acc_decs.reserve(e->mem, 8);
        if (st == GPAP_OK) st = e->scratch_i32.reserve(e->mem, 64);
        if (st != GPAP_OK) break;
        st = build_flush_cache(e, f);
    } while (0);
    return st;
}

/* engine_init, then hand the engine out; on failure free it, and with it the device. */
static gpap_status engine_finish(gpap_engine *e, const gpap_formula *f,
                                 const gpap_engine_options &o, gpap_engine **out) {
    const gpap_status st = engine_init(e, f, o);
    if (st != GPAP_OK) {
        gpap_engine_free(e);
        return st;
    }
    *out = e;
    return GPAP_OK;
}

extern "C" gpap_status gpap_engine_create(const gpap_formula *f, const gpap_engine_options *opts,
                                          gpap_engine **out) {
    if (!f || !out) return GPAP_ERR_ARG;
    *out = nullptr;
    const gpap_engine_options o = options_or_defaults(opts);
    const gpap::GpuDriver *driver = gpap::gpu_driver();     /* $GPAP_BACKEND */
    if (!driver) return GPAP_ERR_ARG;
    gpap::Gpu *g = nullptr;
    GPAP_TRY(driver->open(o.device, &g));
    return engine_finish(engine_on(std::unique_ptr<gpap::Gpu>(g), driver, o.device), f, o, out);
}

gpap_status gpap::engine_create_on(const gpap_formula *f, const gpap_engine_options *opts,
                                   std::unique_ptr<gpap::Gpu> gpu, gpap_engine **out) {
    if (out) *out = nullptr;
    if (!f || !gpu || !out) return GPAP_ERR_ARG;    /* `gpu`, if any, goes with this scope */
    const gpap_engine_options o = options_or_defaults(opts);
    return engine_finish(engine_on(std::move(gpu), nullptr, o.device), f, o, out);
}

extern "C" void gpap_engine_free(gpap_engine *e) {
    delete e;                       /* releases every DevBuf, then the device (member order) */
}

extern "C" gpap_status gpap_engine_set_mode(gpap_engine *e, gpap_mode mode) {
    if (!e) return GPAP_ERR_ARG;
    GPAP_TRY(refuse_while_queued(e, "gpap_engine_set_mode"));
    /* Pinning clears auto; asking for auto hands the choice back to reset(K). The sampler pins
     * its chunk's kernel so a short final reset cannot switch mid-measurement. */
    e->auto_mode = (mode == GPAP_MODE_AUTO) ? 1 : 0;
    if (!e->auto_mode) e->mode = mode;
    else if (e->K > 0) e->mode = resolve_mode(e, e->K);   /* the env pin survives, per resolve_mode */
    return GPAP_OK;
}

extern "C" gpap_mode gpap_engine_mode(const gpap_engine *e) { return e ? e->mode : GPAP_MODE_SCALAR; }
extern "C" int32_t gpap_engine_auto(const gpap_engine *e) {
    /* auto_mode alone is not the answer: $GPAP_KERNEL pins through it. */
    return (e && e->auto_mode && e->env_mode == GPAP_MODE_AUTO) ? 1 : 0;
}
extern "C" int32_t gpap_engine_shift(const gpap_engine *e) { return e ? e->fs->shift : 0; }
extern "C" int32_t gpap_engine_k(const gpap_engine *e) { return e ? e->K : 0; }
extern "C" int32_t gpap_engine_num_vars(const gpap_engine *e) { return e ? e->fs->num_vars : 0; }
extern "C" int32_t gpap_engine_num_clauses(const gpap_engine *e) {
    return e ? e->fs->num_clauses : 0;
}
/* Engine-side: it copies what it needs at create time, so a C consumer may free the formula. */
extern "C" int32_t gpap_engine_num_long(const gpap_engine *e) { return e ? e->fs->num_long : 0; }
extern "C" int gpap_engine_flush_conflict(const gpap_engine *e) { return e ? e->fs->flush_conflict : 0; }

extern "C" const char *gpap_backend(void) {
    const gpap::GpuDriver *d = gpap::gpu_driver();
    return d ? d->name : nullptr;
}
extern "C" const char *gpap_engine_backend(const gpap_engine *e) {
    return e ? e->gpu->backend() : "";
}
extern "C" const char *gpap_engine_device_name(const gpap_engine *e) {
    return e ? e->gpu->device_name() : "";
}
extern "C" int32_t gpap_device_count(void) {
    const gpap::GpuDriver *d = gpap::gpu_driver();
    return d ? d->count() : 0;
}
extern "C" gpap_status gpap_device_info_get(int device, gpap_device_info *out) {
    if (!out) return GPAP_ERR_ARG;
    const gpap::GpuDriver *d = gpap::gpu_driver();
    if (!d) return GPAP_ERR_ARG;
    GPAP_TRY(d->describe(device, out));
    gpap::GpuMemory mem;
    if (d->memory(device, &mem) == GPAP_OK && mem.source == gpap::GpuMemory::DEVICE)
        out->free_bytes = mem.free;
    return GPAP_OK;
}
extern "C" double gpap_engine_clock_hz(const gpap_engine *e) {
    return e ? e->dev->clock_hz : 0.0;
}

/* ------------------------------------------------------------------ reset */

/* Whether the batch is sized against a memory limit or a host's grant, whose bytes are fixed
 * between calls: there a row buffer held past what the sizing counted would pass the bound, so a
 * smaller batch refits the rows. The default budget reads free memory, which moves a little
 * between calls; a refit there would reallocate the rows at nearly every sizing, and the rows a
 * smaller batch keeps are already held, outside the free memory the reserve is kept in. */
static bool exact_sizing(const gpap_engine *e) {
    if (e->dev->mem_source == gpap::GpuMemory::GRANT) return true;
    gpap::MemState acct;
    return e->mem.account && gpap::mem_state(e->mem.account, &acct) == GPAP_OK &&
           acct.limit > 0;
}

/* Device bytes this engine holds: its own buffers and its formula's, which is its alone while
 * no other engine runs on it (one formula per engine today). Where a formula is ever shared, the
 * "others" here and in engine_batch must count it once, on the account, not once per engine. */
static int64_t engine_held(const gpap_engine *e) {
    return e->mem.held() + (e->fs ? e->fs->mem.held() : 0);
}

bool gpap::rows_may_stay(const gpap_engine *e) {
    gpap::MemState acct;
    return e->mem.account && gpap::mem_state(e->mem.account, &acct) == GPAP_OK && acct.limit > 0 &&
           acct.held <= engine_held(e);
}

/* The row state for K rows. A buffer only grows, so a smaller batch keeps a bigger one's rows,
 * except with `fit`: then a buffer bigger than K rows is given back and taken at K's size. The
 * sizing credits the engine's own row state as reused by the next batch (engine_batch), which
 * holds for a bigger batch and, under an exact bound, only if a smaller one fits its buffers to
 * itself. Only a caller that re-initializes every row afterwards may pass `fit` (a reset, a
 * queued call's start): apply and trajectory run on rows whose contents a refit would lose.
 * `keep` (> K) spares buffers of up to that many rows, which the call's sizing already counted: a
 * chunk loop's short last chunk keeps the rows its first chunk took (engine_reset_keeping), and
 * a queued call those of a bigger one before it (rows_may_stay). */
static gpap_status ensure_state(gpap_engine *e, int32_t K, bool fit = false, int32_t keep = 0) {
    /* gpap_trail_cap (calibrate.cpp) is the one definition, shared with the sizing model. */
    const int32_t cap = gpap_trail_cap(e->fs->num_vars);
    if (cap > e->trail_cap) e->trail_cap = cap;
    const size_t keep_rows = (size_t)std::max(K, keep);
    /* The packed words and the trail are ROW BUFFERS, which a plug whose device limits one
     * buffer may hold in pieces of whole rows (Gpu::alloc_rows; engine_batch sizes them as
     * such). The bitmap is held whole: a trail row is wider than sixteen bitmap rows (4(N + the
     * trail's slack) bytes against 4 ceil(N / 16)), so every batch the pieces allow keeps it
     * under the limit, and a split bitmap would be a path no batch runs. engine_batch counts it
     * whole, so that holds even where it would not. */
    struct RowBuf {
        DevBuf *b;
        size_t row_bytes;
        bool pieces;
    };
    std::vector<RowBuf> state = {
        {&e->packed, (size_t)e->fs->num_long * e->fs->pw() * sizeof(int32_t), true},
        {&e->abits, (size_t)e->fs->nw * sizeof(int32_t), false},
        {&e->active, 1, false},
        {&e->conflict, 1, false},
        {&e->trail, (size_t)e->trail_cap * sizeof(int32_t), true},
    };
    for (DevBuf *b : {&e->nprops, &e->nops, &e->ndecs, &e->nrounds})
        state.push_back({b, sizeof(int32_t), false});
    for (Selection &sel : e->slots) state.push_back({&sel.mask, 1, false});
    /* A refit gives back every buffer that is too big before it takes one: under a limit lowered
     * since, one taken while the rest still hold the old rows would be refused, on this call and
     * on every later one. */
    if (fit)
        for (const RowBuf &r : state)
            if (r.b->bytes > keep_rows * r.row_bytes) r.b->release();
    for (const RowBuf &r : state)
        GPAP_TRY(r.pieces ? r.b->reserve_rows(e->mem, (size_t)K, r.row_bytes)
                          : r.b->reserve(e->mem, (size_t)K * r.row_bytes));
    return GPAP_OK;
}

/* After a refused grow: ensure_state frees each buffer before it grows it, so a refusal part-way
 * (a memory limit, the device) leaves some of the old rows' buffers gone. Holding K rows over
 * them would send the next launch or readout through freed memory, and on CUDA an illegal
 * address loses the context: the engine holds no rows instead, as after a trim, until a reset
 * succeeds. Returns `st`. */
static gpap_status drop_rows(gpap_engine *e, gpap_status st) {
    e->K = 0;
    e->packed_clean_rows = 0;
    for (Selection &s : e->slots) {
        s.rows_valid = false;
        s.count = 0;
        s.selected = false;
    }
    return st;
}

/* Bytes the engine holds in the row state ensure_state grows, which its next batch reuses: a
 * buffer grows in place and frees itself before it allocates, so a new batch never needs these
 * bytes and its own at once, and under an exact bound a smaller batch refits them (ensure_state's
 * `fit`) to itself, or to at most the rows its own sizing found room for (`keep`). Not staging_a:
 * a caller whose matrix is narrower than the last one's leaves part of it held. Keep the list in
 * step with ensure_state. */
static int64_t row_buffers_held(const gpap_engine *e) {
    int64_t n = 0;
    for (const DevBuf *b : {&e->packed, &e->abits, &e->active, &e->conflict, &e->trail,
                            &e->nprops, &e->nops, &e->ndecs, &e->nrounds})
        n += (int64_t)b->bytes;
    for (const Selection &s : e->slots) n += (int64_t)s.mask.bytes;
    return n;
}

/* The row state (ensure_state's list) and the call buffers that grow with a batch go; the
 * formula, its flush cache and the pair masks stay. The next reset grows the rows back from
 * nothing, so it broadcasts the baseline in full (packed_clean_rows is dropped here). */
extern "C" gpap_status gpap_engine_trim(gpap_engine *e) {
    if (!e) return GPAP_ERR_ARG;
    GPAP_TRY(refuse_while_queued(e, "gpap_engine_trim"));
    GPAP_TRY(use_ctx(e));
    for (DevBuf *b : {&e->packed, &e->abits, &e->active, &e->conflict, &e->trail, &e->nprops,
                      &e->nops, &e->ndecs, &e->nrounds, &e->staging_a, &e->staging_b})
        b->release();
    for (Selection &s : e->slots) {
        s.mask.release();
        s.rows.release();
        s.host_rows.clear();
        s.count = 0;
        s.rows_valid = false;
        s.selected = false;
    }
    e->K = 0;
    e->packed_clean_rows = 0;
    e->abits_diverged = 0;
    return GPAP_OK;
}

extern "C" int64_t gpap_engine_mem_held(const gpap_engine *e, gpap_mem_kind kind) {
    if (!e) return 0;
    /* The formula's holder counts FORMULA bytes only: with the engine's kept buffers it is
     * what a trim keeps (GPAP_MEM_FORMULA). */
    const int64_t formula = e->mem.formula + (e->fs ? e->fs->mem.held() : 0);
    return kind == GPAP_MEM_FORMULA ? formula
           : kind == GPAP_MEM_ROWS  ? e->mem.rows
                                    : formula + e->mem.rows;
}
extern "C" gpap_bound gpap_engine_batch_bound(const gpap_engine *e) {
    return e ? e->bound : GPAP_BOUND_NONE;
}

gpap_status gpap::engine_reset_keeping(gpap_engine *e, int32_t K, int32_t keep) {
    if (!e || K <= 0) return GPAP_ERR_ARG;
    GPAP_TRY(refuse_while_queued(e, "gpap_engine_reset"));
    GPAP_TRY(use_ctx(e));
    /* A grow is a realloc, so the packed rows are gone and no longer the baseline — dropped on
     * FAILURE too, or the next reset takes the lite path over an uninitialized buffer. */
    const size_t packed_cap = e->packed.bytes;
    const bool refit = exact_sizing(e) || e->refit_next;
    e->refit_next = false;
    const gpap_status alloc = ensure_state(e, K, refit, keep);
    if (alloc != GPAP_OK || e->packed.bytes != packed_cap) e->packed_clean_rows = 0;
    if (alloc != GPAP_OK) return drop_rows(e, alloc);
    e->K = K;
    /* Resolve the kernel for THIS K: cheap, and the one place every entry point passes through. */
    if (e->auto_mode) e->mode = resolve_mode(e, K);
    for (int i = 0; i < GPAP_SLOTS; ++i) {
        e->slots[i].rows_valid = false;
        e->slots[i].count = 0;
        e->slots[i].selected = false;    /* a new chunk selects nothing until asked to */
    }
    if (!e->fs->flush_ready) return GPAP_OK;                 /* construction path: caller seeds */
    if (e->clean_enabled && e->packed_clean_rows >= K) {
        /* RESET-LITE: the previous launch was CLEAN-mode (or nothing dirtied since the last
         * broadcast), so the packed rows already ARE the baseline and the K*M broadcast — most
         * of a probe chunk's wall — is skipped. Gated on clean_enabled, so GPAP_CLEAN=0 is exact
         * legacy behaviour (docs/findings/CLEAN_MODE_FINDINGS.md). */
        e->resets_lite++;
    } else {
        GPAP_TRY(broadcast_rows(e, e->packed, e->fs->packed_flushed,
                                e->fs->num_long * e->fs->pw(), K));
        if (K > e->packed_clean_rows) e->packed_clean_rows = K;
        e->resets_full++;
    }
    GPAP_TRY(broadcast_rows(e, e->abits, e->fs->abits_flushed, e->fs->nw, K));
    e->abits_diverged = 0;            /* abits are the baseline again, same as packed */
    GPAP_TRY(fill_flags(e, e->active, e->fs->flush_conflict ? 0 : 1, K));
    GPAP_TRY(fill_flags(e, e->conflict, e->fs->flush_conflict ? 1 : 0, K));
    return GPAP_OK;
}

extern "C" gpap_status gpap_engine_reset(gpap_engine *e, int32_t K) {
    return gpap::engine_reset_keeping(e, K, K);
}

extern "C" gpap_status gpap_engine_recache_flush(gpap_engine *e) {
    if (!e) return GPAP_ERR_ARG;
    GPAP_TRY(refuse_while_queued(e, "gpap_engine_recache_flush"));
    if (e->K <= 0) {     /* trimmed, or a grow was refused: row 0 is not there to cache */
        set_error("gpap_engine_recache_flush: the engine holds no rows (after gpap_engine_trim, or "
                  "a refused reset): reset it and apply what you want cached first");
        return GPAP_ERR_ARG;
    }
    if (e->abits_diverged) {
        /* Refused, not silently wrong: after a CLEAN launch packed holds the baseline and abits
         * the fixpoint, so caching that pair yields a baseline whose abits claim literals true
         * packed never decremented. */
        set_error("gpap_engine_recache_flush: the last launch was gpap_engine_apply_clean, which "
                  "restored the packed state to the baseline while the assignment bitmap kept the "
                  "fixpoint — caching that pair would corrupt the flush cache. Re-run the "
                  "assumption with gpap_engine_apply (the plain kernel) and recache that.");
        return GPAP_ERR_ARG;
    }
    GPAP_TRY(use_ctx(e));
    /* Not atomic: two device copies update the two cached buffers, so a failure between them
     * leaves an inconsistent pair. On anything but GPAP_OK, DISCARD THE ENGINE. */
    e->packed_clean_rows = 0;                       /* the baseline itself is moving */
    if (e->fs->num_long)
        GPAP_TRY(e->gpu->copy(e->fs->packed_flushed.ptr, e->packed.ptr,
                              (size_t)e->fs->num_long * e->fs->pw() * sizeof(int32_t)));
    GPAP_TRY(e->gpu->copy(e->fs->abits_flushed.ptr, e->abits.ptr, (size_t)e->fs->nw * sizeof(int32_t)));
    int8_t c0 = 0;
    GPAP_TRY(e->gpu->download(&c0, e->conflict.ptr, 0, 1));
    e->fs->flush_conflict = c0 ? 1 : 0;
    return GPAP_OK;
}

/* ------------------------------------------------------------------ changing the clauses */

namespace {

/* The counters a change of the clauses leaves alone: its flush is bookkeeping, as create's is,
 * so a caller's counts (mining's implications and resets) read as if a new engine had been
 * built. The device's three move only when the change propagates (`launches_any`), so a change
 * that does not saves their six transfers. */
struct CounterState {
    bool launches_any = false;
    int64_t acc[3] = {0, 0, 0};
    int64_t host_ops = 0, host_props = 0, host_decs = 0, launches = 0;
    int64_t resets_full = 0, resets_lite = 0;
};

gpap_status counters_save(gpap_engine *e, bool launches_any, CounterState *c) {
    c->launches_any = launches_any;
    if (launches_any) {
        GPAP_TRY(e->gpu->download(&c->acc[0], e->acc_ops.ptr, 0, sizeof(int64_t)));
        GPAP_TRY(e->gpu->download(&c->acc[1], e->acc_props.ptr, 0, sizeof(int64_t)));
        GPAP_TRY(e->gpu->download(&c->acc[2], e->acc_decs.ptr, 0, sizeof(int64_t)));
    }
    c->host_ops = e->host_ops;
    c->host_props = e->host_props;
    c->host_decs = e->host_decs;
    c->launches = e->launches;
    c->resets_full = e->resets_full;
    c->resets_lite = e->resets_lite;
    return GPAP_OK;
}

gpap_status counters_restore(gpap_engine *e, const CounterState &c) {
    e->host_ops = c.host_ops;
    e->host_props = c.host_props;
    e->host_decs = c.host_decs;
    e->launches = c.launches;
    e->resets_full = c.resets_full;
    e->resets_lite = c.resets_lite;
    if (!c.launches_any) return GPAP_OK;
    GPAP_TRY(e->gpu->upload(e->acc_ops.ptr, &c.acc[0], sizeof(int64_t)));
    GPAP_TRY(e->gpu->upload(e->acc_props.ptr, &c.acc[1], sizeof(int64_t)));
    GPAP_TRY(e->gpu->upload(e->acc_decs.ptr, &c.acc[2], sizeof(int64_t)));
    return GPAP_OK;
}

}  // namespace

namespace {

/* The engine on a new formula until commit(): any other way out, a status or an exception that
 * guard_entry turns into one, puts the old formula back, untouched, with the kernel the engine
 * had resolved for it, and leaves no rows of the new shape, keeping the error message the
 * failure set. */
class FormulaSwap {
  public:
    FormulaSwap(gpap_engine *e, std::shared_ptr<gpap::FormulaState> changed)
        : e_(e), old_(std::move(e->fs)), mode_(e->mode) {
        e_->fs = std::move(changed);
    }
    /* The old formula goes, and its record of the clauses comes over, changed as planned: the
     * last step, and one that cannot fail (HostClauses::make_room). */
    void commit(const gpap::FormulaChange &change) {
        committed_ = true;
        e_->fs->clauses = std::move(old_->clauses);
        e_->fs->clauses->apply(change);
        old_.reset();
    }
    ~FormulaSwap() {
        if (committed_) return;
        /* A fixed buffer, not a std::string: nothing in a destructor may throw. */
        char why[1024];
        std::snprintf(why, sizeof why, "%s", gpap::get_error());
        e_->fs = std::move(old_);
        e_->mode = mode_;                 /* the reset(1) resolved it for the new formula */
        if (gpap_engine_trim(e_) != GPAP_OK) drop_rows(e_, GPAP_OK);
        set_error("%s", why);
    }
    FormulaSwap(const FormulaSwap &) = delete;
    FormulaSwap &operator=(const FormulaSwap &) = delete;

  private:
    gpap_engine *e_;
    std::shared_ptr<gpap::FormulaState> old_;
    gpap_mode mode_;
    bool committed_ = false;
};

}  // namespace

/* The one path that changes an engine's clauses, for the calls below, which have checked the
 * arguments' shape; `in_place` is formula_change_plan's. Plan on the host, build the new formula
 * beside the old one (formula_change_build: on the device, from the old one's arrays), propagate
 * what the new clauses force on top of the old baseline, and swap.
 * The old formula is never written, so every failure leaves it in place (gpap.h). */
static gpap_status change_formula(gpap_engine *e, const char *what, const int64_t *remove,
                                  int32_t n_remove, const int32_t *flat_lits,
                                  const int32_t *clause_lens, int32_t n_add,
                                  bool in_place = false) {
    return gpap::guard_entry(what, [&]() -> gpap_status {
        GPAP_TRY(use_ctx(e));
        /* 1. Check the ids and the clauses and work out the change on the host, reading the
         *    baseline's assignment once: a refusal changes nothing. */
        gpap::FormulaChange change;
        GPAP_TRY(gpap::formula_change_plan(*e->fs, what, remove, n_remove, flat_lits, clause_lens,
                                           n_add, in_place, &change));
        /* 2. The rows go: they have the old shape (a row holds a word per long clause), and the
         *    new formula is built in the room they leave. With them goes the claim that some hold
         *    the baseline (packed_clean_rows), false over the new formula even where the shape is
         *    the same: one long clause in another's place. */
        GPAP_TRY(gpap_engine_trim(e));
        /* 3. The new formula, beside the old one: a failure leaves nothing of it. */
        GPAP_TRY(gpap::formula_change_build(*e->fs, e->splice, e->mem, &change));
        /* 4. Propagate what the new clauses force on row 0 over the new formula and make the
         *    fixpoint its baseline (gpap_assume_units' path), with the counters put back. */
        const bool propagates = !change.state->flush_conflict && !change.forced.empty();
        CounterState saved;
        GPAP_TRY(counters_save(e, propagates, &saved));
        FormulaSwap swap(e, std::move(change.state));
        gpap_status st = gpap::engine_reset_keeping(e, 1, 1);
        if (st == GPAP_OK && propagates) {
            st = gpap_engine_apply(e, change.forced.data(), (int32_t)change.forced.size());
            if (st == GPAP_OK) st = gpap_engine_recache_flush(e);
        }
        if (st != GPAP_OK) {
            const std::string why = gpap::get_error();     /* the launch's, not the restore's */
            (void)counters_restore(e, saved);
            set_error("%s", why.c_str());
            return st;                                    /* the swap puts the old formula back */
        }
        GPAP_TRY(counters_restore(e, saved));
        /* 5. Commit: the old formula goes, and a sampler of the old shape refuses from here. */
        swap.commit(change);
        e->formula_version++;
        return GPAP_OK;
    });
}

/* Only empty clauses have no literal to point at, so a NULL *flat_lits is theirs: the builder
 * wants a pointer, and reads nothing through the one it gets here. */
static gpap_status check_new_clauses(const char *what, const int32_t **flat_lits,
                                     const int32_t *clause_lens, int32_t n) {
    static const int32_t kNoLiteral = 0;
    if (n < 0 || (n > 0 && !clause_lens)) {
        set_error("%s: %s", what, n < 0 ? "the number of clauses to add must not be negative"
                                        : "clause_lens must not be NULL");
        return GPAP_ERR_ARG;
    }
    if (*flat_lits) return GPAP_OK;
    for (int32_t i = 0; i < n; ++i)
        if (clause_lens[i] != 0) {
            set_error("%s: flat_lits is NULL, but clause %d has %d literal(s)", what, i,
                      clause_lens[i]);
            return GPAP_ERR_ARG;
        }
    *flat_lits = &kNoLiteral;
    return GPAP_OK;
}

extern "C" gpap_status gpap_engine_add_clauses(gpap_engine *e, const int32_t *flat_lits,
                                               const int32_t *clause_lens, int32_t n) {
    static const char *const what = "gpap_engine_add_clauses";
    if (!e) {
        set_error("%s: engine must not be NULL", what);
        return GPAP_ERR_ARG;
    }
    GPAP_TRY(check_new_clauses(what, &flat_lits, clause_lens, n));
    if (n == 0) return GPAP_OK;    /* as gpap_assume_units with no literal: nothing changes */
    GPAP_TRY(refuse_while_queued(e, what));
    return change_formula(e, what, nullptr, 0, flat_lits, clause_lens, n);
}

extern "C" gpap_status gpap_engine_update_clauses(gpap_engine *e, const int64_t *remove,
                                                  int32_t n_remove, const int32_t *flat_lits,
                                                  const int32_t *clause_lens, int32_t n_add) {
    static const char *const what = "gpap_engine_update_clauses";
    if (!e || n_remove < 0 || (n_remove > 0 && !remove)) {
        set_error("%s: %s", what,
                  !e             ? "engine must not be NULL"
                  : n_remove < 0 ? "the number of clauses to remove must not be negative"
                                 : "remove must not be NULL");
        return GPAP_ERR_ARG;
    }
    GPAP_TRY(check_new_clauses(what, &flat_lits, clause_lens, n_add));
    if (n_remove == 0 && n_add == 0) return GPAP_OK;       /* nothing changes, the rows stay */
    GPAP_TRY(refuse_while_queued(e, what));
    return change_formula(e, what, remove, n_remove, flat_lits, clause_lens, n_add);
}

gpap_status gpap::engine_replace_clauses(gpap_engine *e, const char *what, const int64_t *ids,
                                         const int32_t *flat_lits, const int32_t *clause_lens,
                                         int32_t n) {
    if (n == 0) return GPAP_OK;
    GPAP_TRY(refuse_while_queued(e, what));
    return change_formula(e, what, ids, n, flat_lits, clause_lens, n, /*in_place=*/true);
}

extern "C" gpap_status gpap_engine_clause_ids(const gpap_engine *e, int64_t *ids_out,
                                              int64_t *next_out) {
    if (!e) {
        set_error("gpap_engine_clause_ids: engine must not be NULL");
        return GPAP_ERR_ARG;
    }
    const gpap::HostClauses &has = *e->fs->clauses;
    if (ids_out)
        for (int32_t c = 0; c < has.count(); ++c) ids_out[c] = has.id(c);
    if (next_out) *next_out = has.next_id();
    return GPAP_OK;
}

/* ------------------------------------------------------------------ entry point 1 */

static gpap_status apply_common(gpap_engine *e, gpap::GpuMem decisions, int32_t L, int clean) {
    if (!e || L < 0 || (L > 0 && !decisions)) return GPAP_ERR_ARG;
    GPAP_TRY(refuse_while_queued(e, "gpap_engine_apply"));
    /* The per-launch counters describe THE LAST CALL and reset() does not clear them, so a
     * zero-width apply must — which is why this sits above the L == 0 return. */
    GPAP_TRY(use_ctx(e));
    GPAP_TRY(e->nprops.zero());
    GPAP_TRY(e->nops.zero());
    GPAP_TRY(e->ndecs.zero());
    if (L == 0) return GPAP_OK;                     /* no assumptions: nothing to propagate */
    /* Same guard the packed readouts carry: after a CLEAN launch packed is the BASELINE while
     * the bitmap holds the fixpoint, so propagating again would corrupt counts. */
    GPAP_TRY(gpap::engine_reject_if_packed_is_baseline(e, "gpap_engine_apply"));
    /* No width argument: the trail is bounded by the variable count, not the assumed width
     * (dedup — see gpap_trail_cap). */
    GPAP_TRY(ensure_state(e, e->K));

    /* Dirty from here; a completed CLEAN launch puts the claim back after the last GPAP_TRY. */
    const int32_t clean_rows_prev = e->packed_clean_rows;
    e->packed_clean_rows = 0;

    const std::string key = fixpoint_key(clean ? "fixpoint_clean" : "fixpoint", *e->fs,
                                         e->mode == GPAP_MODE_WAVE ? 1 : 0);
    const int32_t M = e->fs->num_long, NW = e->fs->nw, B = L, cap = e->trail_cap;
    if (clean)        /* init_ptr (packed_flushed) is what the tail restores */
        GPAP_TRY(e->gpu->run(key.c_str(), e->K, 1,
                             {buf(e->packed), buf(e->abits), buf(e->active), buf(e->conflict),
                              buf(decisions), buf(e->fs->occ_off), buf(e->fs->occ_mid), buf(e->fs->occ_cls),
                              buf(e->fs->packed_flushed), buf(e->trail), buf(e->nprops), buf(e->nops),
                              buf(e->ndecs), i32(M), i32(NW), i32(B), i32(cap),
                              i32(e->fs->shift)}));
    else
        GPAP_TRY(e->gpu->run(key.c_str(), e->K, 1,
                             {buf(e->packed), buf(e->abits), buf(e->active), buf(e->conflict),
                              buf(decisions), buf(e->fs->occ_off), buf(e->fs->occ_mid), buf(e->fs->occ_cls),
                              buf(e->trail), buf(e->nprops), buf(e->nops), buf(e->ndecs), i32(M),
                              i32(NW), i32(B), i32(cap), i32(e->fs->shift)}));
    e->launches++;
    /* Record what the launch did BEFORE anything that can fail: the accumulate() calls below can
     * return GPAP_ERR_CUDA (a deferred async fault), and an unrecorded divergence would leave the
     * packed readouts taking BASELINE for fixpoint. */
    for (int i = 0; i < GPAP_SLOTS; ++i) e->slots[i].rows_valid = false;
    /* CLEAN leaves packed at the baseline and abits at the fixpoint; plain leaves both there. */
    e->abits_diverged = clean ? 1 : 0;
    GPAP_TRY(accumulate(e, e->nops, e->acc_ops, e->K));
    GPAP_TRY(accumulate(e, e->nprops, e->acc_props, e->K));
    GPAP_TRY(accumulate(e, e->ndecs, e->acc_decs, e->K));
    /* Last: this one PERMITS the next reset to skip the broadcast, so it holds only if the
     * restore tail ran to completion. */
    if (clean) e->packed_clean_rows = clean_rows_prev;
    return GPAP_OK;
}

extern "C" gpap_status gpap_engine_apply_dev(gpap_engine *e, const int32_t *decisions_dev,
                                             int32_t L) {
    if (!e || L < 0 || (L > 0 && !decisions_dev)) return GPAP_ERR_ARG;
    gpap::GpuMem dec = 0;
    if (L > 0) GPAP_TRY(e->gpu->adopt(reinterpret_cast<uintptr_t>(decisions_dev), &dec));
    return apply_common(e, dec, L, 0);
}

extern "C" gpap_status gpap_engine_apply(gpap_engine *e, const int32_t *decisions_host,
                                         int32_t L) {
    if (!e || L < 0 || (L > 0 && !decisions_host)) return GPAP_ERR_ARG;
    /* L == 0 is legal and a no-op ("is the formula itself conflicting?"). Handled in
     * apply_common, which is where the counters are zeroed. */
    if (L == 0) return apply_common(e, 0, 0, 0);
    GPAP_TRY(use_ctx(e));
    GPAP_TRY(stage(e, e->staging_a, decisions_host, (size_t)e->K * L * sizeof(int32_t)));
    return apply_common(e, e->staging_a.ptr, L, 0);
}

extern "C" gpap_status gpap_engine_apply_clean(gpap_engine *e, const int32_t *decisions_host,
                                               int32_t L) {
    if (!e || L < 0 || (L > 0 && !decisions_host)) return GPAP_ERR_ARG;
    if (L == 0) return apply_common(e, 0, 0, 1);                             /* as above */
    if (!e->clean_enabled) return gpap_engine_apply(e, decisions_host, L);   /* GPAP_CLEAN=0 */
    GPAP_TRY(use_ctx(e));
    GPAP_TRY(stage(e, e->staging_a, decisions_host, (size_t)e->K * L * sizeof(int32_t)));
    return apply_common(e, e->staging_a.ptr, L, 1);
}

/* ------------------------------------------------------------------ entry point 2 */

static gpap_status trajectory_common(gpap_engine *e, gpap::GpuMem order, int32_t P,
                                     int32_t n_support, int32_t B, int64_t seed, int soft,
                                     int32_t *max_rounds_out) {
    if (!e || P < 0 || B <= 0 || (P > 0 && !order)) return GPAP_ERR_ARG;
    GPAP_TRY(refuse_while_queued(e, "gpap_engine_trajectory"));
    /* n_support ends decision phase 1 and the kernel walks `order` to it, so n_support > P
     * reads past the caller's buffer. O(1) to refuse. */
    if (n_support < 0 || n_support > P) {
        set_error("gpap_engine_trajectory: n_support=%d must lie in [0, P=%d] — it is the end of "
                  "decision phase 1, so a larger value reads past `order`", n_support, P);
        return GPAP_ERR_ARG;
    }
    GPAP_TRY(use_ctx(e));
    /* Above the P == 0 return, as in apply_common: skipping it reports the last launch. */
    GPAP_TRY(e->nprops.zero());
    GPAP_TRY(e->nops.zero());
    GPAP_TRY(e->ndecs.zero());
    GPAP_TRY(e->nrounds.zero());
    if (P == 0) {
        /* Nothing to decide (every variable already determined): each active row is a model. */
        if (max_rounds_out) *max_rounds_out = 0;
        for (int i = 0; i < GPAP_SLOTS; ++i) e->slots[i].rows_valid = false;
        return GPAP_OK;
    }
    /* Entry point 2 needs the same guard — worse here, since the line below would record the
     * pair as consistent and hide it. */
    GPAP_TRY(gpap::engine_reject_if_packed_is_baseline(e, "gpap_engine_trajectory"));
    GPAP_TRY(ensure_state(e, e->K));
    e->packed_clean_rows = 0;       /* a trajectory dirties without a restorable record */
    e->abits_diverged = 0;          /* ...but it leaves packed and abits CONSISTENT */

    const std::string key = traj_key(*e->fs, e->mode == GPAP_MODE_WAVE ? 1 : 0,
                                     e->vscan ? 1 : 0, soft ? 1 : 0);
    const int32_t M = e->fs->num_long, NW = e->fs->nw, cap = e->trail_cap, max_rounds = 1 << 30;
    GPAP_TRY(e->gpu->run(key.c_str(), e->K, 1,
                         {buf(e->packed), buf(e->abits), buf(e->active), buf(e->conflict),
                          buf(order), buf(e->fs->occ_off), buf(e->fs->occ_mid), buf(e->fs->occ_cls),
                          buf(e->trail), buf(e->nrounds), buf(e->nops), buf(e->nprops),
                          buf(e->ndecs), i32(M), i32(NW), i32(P), i32(n_support), i32(B), i32(cap),
                          i32(max_rounds), i64(seed), i32(e->fs->shift)}));
    e->launches++;
    /* Invalidated BEFORE the fallible accumulates: a surviving selection describes the past. */
    for (int i = 0; i < GPAP_SLOTS; ++i) e->slots[i].rows_valid = false;
    GPAP_TRY(accumulate(e, e->nops, e->acc_ops, e->K));
    GPAP_TRY(accumulate(e, e->nprops, e->acc_props, e->K));
    GPAP_TRY(accumulate(e, e->ndecs, e->acc_decs, e->K));

    if (max_rounds_out) {                                   /* one sync, as run_trajectory does */
        *max_rounds_out = 0;
        if (e->K > 0) {
            std::vector<int32_t> rounds((size_t)e->K);
            GPAP_TRY(e->gpu->download(rounds.data(), e->nrounds.ptr, 0,
                                      (size_t)e->K * sizeof(int32_t)));
            *max_rounds_out = *std::max_element(rounds.begin(), rounds.end());
        }
    }
    return GPAP_OK;
}

extern "C" gpap_status gpap_engine_trajectory_dev(gpap_engine *e, const int32_t *order_dev,
                                                  int32_t P, int32_t n_support, int32_t B,
                                                  int64_t seed, int soft,
                                                  int32_t *max_rounds_out) {
    if (!e || P < 0 || B <= 0 || (P > 0 && !order_dev)) return GPAP_ERR_ARG;
    gpap::GpuMem order = 0;
    if (P > 0) GPAP_TRY(e->gpu->adopt(reinterpret_cast<uintptr_t>(order_dev), &order));
    return trajectory_common(e, order, P, n_support, B, seed, soft, max_rounds_out);
}

extern "C" gpap_status gpap_engine_trajectory(gpap_engine *e, const int32_t *order_host, int32_t P,
                                              int32_t n_support, int32_t B, int64_t seed, int soft,
                                              int32_t *max_rounds_out) {
    if (!e || !order_host || P < 0) return GPAP_ERR_ARG;
    /* Range-check the order here, where the array is host-side and walked anyway: a v past N
     * writes into a LATER ROW's bitmap, so row A's bad input changes row B's answer. */
    for (int32_t i = 0; i < P; ++i)
        if (order_host[i] < 0 || order_host[i] >= e->fs->num_vars) {
            set_error("gpap_engine_trajectory: order[%d] = %d is not a variable index in "
                      "[0, %d)", i, order_host[i], e->fs->num_vars);
            return GPAP_ERR_ARG;
        }
    GPAP_TRY(use_ctx(e));
    GPAP_TRY(stage(e, e->staging_a, order_host, (size_t)P * sizeof(int32_t)));
    return trajectory_common(e, e->staging_a.ptr, P, n_support, B, seed, soft, max_rounds_out);
}

/* ------------------------------------------------------------------ the queue */

namespace {

/* The queue's kernel, and the fixpoint's probe kernel, each in two builds (bcp.py, _claim):
 * `stop` for a launch whose header holds a deadline, which reads the clock before each claim,
 * and the plain one for a launch with none, whose claim loop is the one it had before the
 * stop (issue 99). */
std::string queue_key(const gpap::FormulaState &F, int wave, bool stop) {
    return (stop ? "queue_stop." : "queue.") + F.tag() + ".w" +
           std::to_string(wave);
}

std::string probe_key(const gpap::FormulaState &F, int wave, bool stop) {
    return (stop ? "probe_stop." : "probe.") + F.tag() + ".w" +
           std::to_string(wave);
}

/* The host's steady clock in seconds, as a double: a queued call's deadlines are kept and
 * mapped in doubles, so an infinite or huge budget never overflows a time_point. */
double host_seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

/* The vivify kernels (bcp.py), each in the queue kernel's two builds: `family` is "vivify" (the
 * walk), "vivify_win" (a window's shared base) or "vivify_prefix" (the prefix rule). */
std::string vivify_key(const char *family, const gpap::FormulaState &F, int wave, bool stop) {
    return std::string(family) + (stop ? "_stop." : ".") + F.tag() + ".w" +
           std::to_string(wave);
}

}  // namespace

namespace gpap {

gpap_status QueuedCall::begin(int32_t requested, int64_t n_sets, int64_t width,
                              int64_t first_block, int64_t fold_units, bool marks,
                              int64_t extra_bytes, bool chunked) {
    gpap_engine *e = e_;
    if (!e || rows_ > 0 || fold_units < 0 || extra_bytes < 0) {
        set_error("QueuedCall::begin: %s", !e ? "engine must not be NULL"
                                       : rows_ > 0 ? "already begun"
                                       : fold_units < 0 ? "fold_units < 0" : "extra_bytes < 0");
        return GPAP_ERR_ARG;
    }
    GPAP_TRY(refuse_while_queued(e, "QueuedCall::begin"));   /* one call holds the rows */
    /* On a device whose long kernels a watchdog kills, a launch stops after a slice, or keeps
     * the clock's rule where it cannot stop (queue_blocks.hpp). $GPAP_QUEUE_WATCHDOG=0|1
     * overrides what the device reported; any other value refuses the call, since one read as
     * "off" by mistake gives a display GPU full launches. Read on every call; empty is
     * unset. */
    bool watchdog = e->dev->kernel_watchdog;
    if (const char *wd = std::getenv("GPAP_QUEUE_WATCHDOG"); wd && *wd) {
        if (std::strcmp(wd, "0") != 0 && std::strcmp(wd, "1") != 0) {
            set_error("GPAP_QUEUE_WATCHDOG=%s: must be 0 or 1", wd);
            return GPAP_ERR_ARG;
        }
        watchdog = wd[0] == '1';
    }
    /* Where the device has a clock, a launch stops itself at its deadline (run_jobs).
     * $GPAP_QUEUE_CLOCK=0 runs the call as on a device without one, on the clock's rule, for
     * A/Bs; =1 requires one, so a device without a clock refuses the call rather than run it
     * on that rule (a test that counts on the stop then fails where it cannot hold). The
     * OpenCL plug also reads it, once, and with 0 compiles bcp.cl without a clock.
     * $GPAP_QUEUE_SLICE is a watchdog's launch length in seconds, 0 for one job a launch. Any
     * other value refuses the call: a slice read as zero by mistake would give every launch one
     * job. Read on every call; empty is unset. */
    int clock_switch = -1;
    if (const char *ce = std::getenv("GPAP_QUEUE_CLOCK"); ce && *ce) {
        if (std::strcmp(ce, "0") != 0 && std::strcmp(ce, "1") != 0) {
            set_error("GPAP_QUEUE_CLOCK=%s: must be 0 or 1", ce);
            return GPAP_ERR_ARG;
        }
        clock_switch = ce[0] - '0';
    }
    double slice = kQueueWatchdogSliceS;
    if (const char *sl = std::getenv("GPAP_QUEUE_SLICE"); sl && *sl) {
        char *end = nullptr;
        errno = 0;
        const double v = std::strtod(sl, &end);
        if (errno || *end || !std::isfinite(v) || v < 0.0) {
            set_error("GPAP_QUEUE_SLICE=%s: must be a finite number of seconds, at least 0", sl);
            return GPAP_ERR_ARG;
        }
        slice = v;
    }
    const double hz = e->dev->clock_hz;
    if (clock_switch == 1 && !(hz > 0.0)) {
        set_error("GPAP_QUEUE_CLOCK=1: %s has no clock a queued launch can stop at",
                  e->gpu->device_name());
        return GPAP_ERR_KERNEL;
    }
    /* A launch's job matrix is one buffer (the cut below): a call whose widest set alone passes
     * the device's one-buffer limit could never launch that set, so it is refused before any
     * set runs, as the chunk sizing refuses a row that fits no buffer, not once the narrower
     * sets before it have run (a pinned batch skips that sizing). */
    if (e->dev->rows_in_one_buffer(4 * std::max<int64_t>(width, 1)) == 0) {
        set_error("a set of %lld literals takes %lld bytes of a launch's job matrix, past the "
                  "%lld bytes this device allows in one buffer", (long long)width,
                  4ll * (long long)width, (long long)e->dev->max_buffer);
        return GPAP_ERR_MEMORY;
    }
    first_ = std::min<int64_t>(std::max<int64_t>(first_block, 1), kQueueMaxJobs);
    fold_units_ = 0;
    mark_ver_ = 0;
    /* A queued row restores itself with CLEAN mode's restore, so $GPAP_CLEAN=0, the escape
     * hatch from that restore, keeps the calls in chunks on the plain kernel too. */
    if (!e->queue_enabled || !e->clean_enabled || !e->fs->flush_ready ||
        e->fs->flush_conflict || e->fs->has_empty_clause) {
        declined_ = !e->queue_enabled         ? "the queue is off ($GPAP_QUEUE=0)"
                    : !e->clean_enabled       ? "CLEAN mode is off ($GPAP_CLEAN=0)"
                    : !e->fs->flush_ready     ? "the formula's root state is not built"
                    : e->fs->has_empty_clause ? "the formula has an empty clause"
                                              : "the formula's own units conflict";
        return GPAP_OK;
    }
    int32_t resident = e->gpu->resident_warps();
    if (resident <= 0) resident = kQueueRowsUnknown;
    /* The rows that fit with this call's launch buffers taken out of the budget. In bytes, not
     * rows: the batch is capped by gpap_default_k_cap, so rows taken off it say nothing of
     * memory. A pin is held to it too. A queued row is the engine's state and its sums: no
     * per-row decision matrix. Where the launch buffers leave no row, the call runs in chunks,
     * which need none of them. A declined call keeps the bound its chunk sizing recorded. */
    const gpap_bound chunk_bound = e->bound;
    const bool chunk_refit = e->refit_next;  /* a declined call runs as its chunk sizing said */
    const gpap_status chunk_status = e->sizing_status;
    const std::string chunk_error = get_error();
    /* WAVE unless pinned: the rows are counted in warps, and a WAVE row is one warp on both
     * backends. A SCALAR row is a warp with one working lane (CUDA) or one work item, so a
     * thirty-second of a warp (OpenCL). */
    const gpap_mode mode = !e->auto_mode                     ? e->mode
                           : e->env_mode != GPAP_MODE_AUTO ? e->env_mode
                                                           : GPAP_MODE_WAVE;
    const int wave = mode == GPAP_MODE_WAVE ? 1 : 0;
    /* Marks where the caller asked, the switch is on and the plug has the probe kernel. */
    const bool want_marks = marks && e->marks_enabled &&
                            e->gpu->has_kernel(probe_key(*e->fs, wave, false).c_str());
    /* A fold's units (QueuedCall::fold), the marks and a caller's own launch buffers (a vivify
     * call's keep flags) are the buffers a call may allocate besides the launch buffers:
     * counted here, as every later allocation must be. Today the readout slice every sizing
     * keeps would hold the first two, so a limit test cannot see either term go; they are
     * counted so that a smaller slice cannot uncover them. */
    const int64_t fit = engine_batch(e, kQueueRowBytes, 0,
                                     queue_call_bytes(n_sets, width) +
                                         fold_units * (int64_t)sizeof(int32_t) +
                                         (want_marks ? probe_mark_bytes(e->fs->num_vars) : 0) +
                                         extra_bytes,
                                     false);
    if (fit <= 0) {                          /* and says nothing of a queue that does not fit */
        refused_ = e->sizing_status != GPAP_OK ? e->sizing_status : GPAP_ERR_MEMORY;
        refused_why_ = get_error();
        e->bound = chunk_bound;
        e->refit_next = chunk_refit;
        e->sizing_status = chunk_status;
        set_error("%s", chunk_error.c_str());
        return GPAP_OK;
    }
    int64_t rows = requested > 0 ? std::min<int64_t>(requested, fit) : fit;
    if (requested > 0 && requested <= fit) e->bound = chunked ? GPAP_BOUND_PIN : GPAP_BOUND_WORK;
    if (rows > resident) e->bound = GPAP_BOUND_USEFUL;   /* rows past it would take no job */
    rows = std::max<int64_t>(std::min<int64_t>(rows, resident), 1);
    if (chunked && n_sets <= rows) {        /* a caller with no chunk loop runs here anyway */
        declined_ = "the call has no more sets than the queue has rows";
        e->bound = chunk_bound;
        e->refit_next = chunk_refit;
        return GPAP_OK;
    }
    if (!e->gpu->has_kernel(queue_key(*e->fs, wave, false).c_str())) {
        /* A device with no WAVE kernel for the formula (no WAVE group, or the int64 word
         * without 64-bit atomics) has the scalar one: a call with no chunk loop (vivify) runs
         * only with it pinned, which the message says. */
        const bool scalar = wave && e->gpu->has_kernel(queue_key(*e->fs, 0, false).c_str());
        declined_ = std::string("the ") + e->gpu->backend() + " backend has no queued " +
                    (wave ? "WAVE" : "scalar") + " kernel for this formula" +
                    (scalar ? "; pin the scalar kernel (GPAP_KERNEL=scalar)" : "");
        e->bound = chunk_bound;
        e->refit_next = chunk_refit;
        return GPAP_OK;
    }

    GPAP_TRY(use_ctx(e));
    /* A grow is a realloc: those rows are no longer the baseline, on failure too. */
    const size_t packed_cap = e->packed.bytes;
    const bool refit = exact_sizing(e) || e->refit_next;
    e->refit_next = false;
    /* A call with fewer sets than the last one keeps its rows, up to the rows that fit beside
     * this call's own buffers: a caller's calls are rarely of one size, and giving the rows
     * back would take and fill them all again on most calls. */
    const int32_t keep =
        (int32_t)(gpap::rows_may_stay(e)
                      ? std::min<int64_t>(fit, std::numeric_limits<int32_t>::max())
                      : rows);
    const gpap_status alloc = ensure_state(e, (int32_t)rows, refit, keep);
    if (alloc != GPAP_OK || e->packed.bytes != packed_cap) e->packed_clean_rows = 0;
    if (alloc != GPAP_OK) return drop_rows(e, alloc);
    /* The buffers hold `rows` from here, and a failure releases what the call holds
     * (~QueuedCall). The marks come after the refit: the sizing counted the rows it gives back
     * as their room. A refused one leaves the rows as a refused reset does. */
    e->K = (int32_t)rows;
    rows_ = (int32_t)rows;
    if (want_marks) {
        const size_t bytes = (size_t)probe_mark_bytes(e->fs->num_vars);
        const gpap_status st = e->probe_marks.reserve(e->mem, bytes);
        if (st != GPAP_OK) return drop_rows(e, st);
    }
    for (int i = 0; i < GPAP_SLOTS; ++i) {
        e->slots[i].rows_valid = false;
        e->slots[i].count = 0;
        e->slots[i].selected = false;
    }
    /* Every row at the baseline, as a reset leaves it: the packed words unless the claim
     * already covers these rows, the bitmap always. */
    if (e->packed_clean_rows < rows) {
        GPAP_TRY(broadcast_rows(e, e->packed, e->fs->packed_flushed,
                                e->fs->num_long * e->fs->pw(), (int32_t)rows));
        e->packed_clean_rows = (int32_t)rows;
        e->resets_full++;
    } else {
        e->resets_lite++;
    }
    GPAP_TRY(broadcast_rows(e, e->abits, e->fs->abits_flushed, e->fs->nw, (int32_t)rows));
    e->abits_diverged = 0;
    /* The rows' flags and per-row counters describe no job: leave them as a reset does. */
    GPAP_TRY(fill_flags(e, e->active, 1, (int32_t)rows));
    GPAP_TRY(fill_flags(e, e->conflict, 0, (int32_t)rows));
    GPAP_TRY(e->nprops.zero());
    GPAP_TRY(e->nops.zero());
    GPAP_TRY(e->ndecs.zero());
    if (want_marks)               /* no literal is marked: zero is no version */
        GPAP_TRY(e->probe_marks.zero());
    e->mode = mode;               /* the queue's kernel, until the call ends */
    e->queued_call = 1;
    watchdog_ = watchdog;
    /* Launches stop only with the kernels built to (queue_stop, and probe_stop for marks),
     * which every plug with a clock ships (gpu_api.hpp, stated_clock_hz). */
    stop_ = clock_switch != 0 && hz > 0.0 &&
            e->gpu->has_kernel(queue_key(*e->fs, wave, true).c_str()) &&
            (!want_marks || e->gpu->has_kernel(probe_key(*e->fs, wave, true).c_str()));
    hz_ = hz;
    slice_s_ = slice;
    /* The job matrix (4 bytes a literal) is one buffer: on a device that limits one, a block
     * holds no more sets of `width` than fit, and the flags and counts it returns are smaller. */
    max_jobs_ = std::min<int64_t>(
        kQueueMaxJobs,
        std::max<int64_t>(e->dev->rows_in_one_buffer(4 * std::max<int64_t>(width, 1)), 1));
    first_ = std::min(first_, max_jobs_);
    fold_units_ = fold_units;
    mark_ver_ = want_marks ? 1 : 0;
    return GPAP_OK;
}

bool QueuedCall::can_fold() const {
    return rows_ > 0 && fold_units_ > 0 && e_->gpu->has_kernel(rebase_key(*e_->fs).c_str());
}

gpap_status QueuedCall::fold(const int32_t *units, int32_t n, std::vector<int32_t> *fixed_out,
                             bool *conflict_out) {
    gpap_engine *e = e_;
    if (!can_fold() || !units || n <= 0 || n > fold_units_ || !fixed_out || !conflict_out) {
        set_error("QueuedCall::fold: bad arguments (n=%d of at most %lld, rows=%d, rebase "
                  "kernel %s)", n, (long long)fold_units_, rows_,
                  e && e->gpu->has_kernel(rebase_key(*e->fs).c_str()) ? "present" : "absent");
        return GPAP_ERR_ARG;
    }
    GPAP_TRY(use_ctx(e));
    gpap::Gpu *g = e->gpu;
    *conflict_out = false;
    fixed_out->clear();
    /* Dirty until the rebase has run: row 0 moves first, the others after it, and a failure in
     * between leaves rows on two baselines. The next call then copies them, and until a reset
     * a packed readout or recache_flush is refused (abits_diverged). */
    e->packed_clean_rows = 0;
    e->abits_diverged = 1;
    /* The marks hold for the baseline this fold moves: a new version leaves them all behind.
     * At the last version the buffer is cleared, so no old mark meets its number again. */
    if (mark_ver_ > 0) {
        if (mark_ver_ == INT32_MAX) {
            GPAP_TRY(e->probe_marks.zero());
            mark_ver_ = 0;
        }
        ++mark_ver_;
    }
    GPAP_TRY(stage(e, e->fold_dec, units, (size_t)n * sizeof(int32_t)));
    /* 1. The units on row 0 alone: the plain fixpoint kernel with one row of n decisions. Every
     *    queued row is at the baseline between launches, so row 0 propagates from it. */
    const int32_t M = e->fs->num_long, NW = e->fs->nw, cap = e->trail_cap;
    const std::string key = fixpoint_key("fixpoint", *e->fs, e->mode == GPAP_MODE_WAVE ? 1 : 0);
    GPAP_TRY(g->run(key.c_str(), 1, 1,
                    {buf(e->packed), buf(e->abits), buf(e->active), buf(e->conflict),
                     buf(e->fold_dec), buf(e->fs->occ_off), buf(e->fs->occ_mid), buf(e->fs->occ_cls),
                     buf(e->trail), buf(e->nprops), buf(e->nops), buf(e->ndecs), i32(M), i32(NW),
                     i32(n), i32(cap), i32(e->fs->shift)}));
    e->launches++;
    GPAP_TRY(accumulate(e, e->nops, e->acc_ops, 1));
    GPAP_TRY(accumulate(e, e->nprops, e->acc_props, 1));
    GPAP_TRY(accumulate(e, e->ndecs, e->acc_decs, 1));
    /* 2. Row 0 is the new baseline, cached as gpap_engine_recache_flush caches it. */
    if (M)
        GPAP_TRY(g->copy(e->fs->packed_flushed.ptr, e->packed.ptr,
                         (size_t)M * e->fs->pw() * sizeof(int32_t)));
    GPAP_TRY(g->copy(e->fs->abits_flushed.ptr, e->abits.ptr, (size_t)NW * sizeof(int32_t)));
    /* 3. Every row to the new baseline, rewriting what the fold's trail reached (bcp.py,
     *    _bcp_rebase_kernel, says why that is all that differs). It reads the trail's length on
     *    the device, so the host waits once per fold, below. After a conflict it rewrites rows
     *    from a conflicting baseline, which the call then leaves unclaimed. */
    GPAP_TRY(g->run(rebase_key(*e->fs).c_str(), rows_, 1,
                    {buf(e->packed), buf(e->abits), buf(e->trail), buf(e->nprops),
                     buf(e->fs->occ_off), buf(e->fs->occ_mid), buf(e->fs->occ_cls),
                     buf(e->fs->packed_flushed), buf(e->fs->abits_flushed), i32(M), i32(NW)}));
    e->launches++;
    int8_t c0 = 0;
    int32_t tail = 0;
    GPAP_TRY(g->download(&c0, e->conflict.ptr, 0, 1));
    GPAP_TRY(g->download(&tail, e->nprops.ptr, 0, sizeof(int32_t)));
    e->fs->flush_conflict = c0 ? 1 : 0;
    if (c0) {
        /* The root conflicts: the rows are left unclaimed, and a packed readout or a recache
         * is refused until a reset (abits_diverged stays set). */
        *conflict_out = true;
        return GPAP_OK;
    }
    fixed_out->resize((size_t)tail);
    if (tail) GPAP_TRY(g->download(fixed_out->data(), e->trail.ptr, 0, (size_t)tail * sizeof(int32_t)));
    /* The per-row counters describe no job, as a queued call leaves them. */
    GPAP_TRY(e->nprops.zero());
    GPAP_TRY(e->nops.zero());
    GPAP_TRY(e->ndecs.zero());
    /* Exactly the call's rows: a row past them, kept from a larger reset, is on the old one. */
    e->packed_clean_rows = rows_;
    e->abits_diverged = 0;
    return GPAP_OK;
}

QueueWork QueuedCall::work() const {
    QueueWork w;
    w.first = first_;
    w.last = last_;
    w.max_jobs = max_jobs_;
    w.last_s = took_;
    w.watchdog = watchdog_;
    w.stop = stop_;
    return w;
}

int64_t QueuedCall::next_block(double seconds_left) const {
    return queue_next_block(work(), seconds_left);
}

gpap_status QueuedCall::stamp() {
    gpap_engine *e = e_;
    GPAP_TRY(e->gpu->run("clock", 1, 1, {buf(e->queue_next)}));
    GPAP_TRY(e->gpu->download(&c0_, e->queue_next.ptr, 8, sizeof(c0_)));
    t0_ = host_seconds();
    return GPAP_OK;
}

gpap_status QueuedCall::run_jobs(int64_t n, double call_at,
                                 const std::function<gpap_status(bool)> &run,
                                 std::vector<int64_t> *sums, int64_t *done_out) {
    gpap_engine *e = e_;
    gpap::Gpu *g = e->gpu;
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<int64_t> part((size_t)e->K * 3);
    sums->assign(part.size(), 0);
    int64_t done = 0;
    for (;;) {
        /* This launch's deadline: the caller's, or a watchdog's slice where that comes first.
         * Whichever was written decides what a stop means, never a reading of the clock
         * afterwards: a slice's stop is resumed, the caller's ends the call. A slice's stop is
         * resumed only while the caller's deadline is ahead: past it, a launch would have to
         * finish one more job (_claim), so the call ends with the jobs that finished. */
        const double now = host_seconds();
        if (done > 0 && now >= call_at) break;
        double at = stop_ ? call_at : inf;
        bool callers = true;
        if (stop_ && watchdog_ && now + slice_s_ < at) {
            at = now + slice_s_;
            callers = false;
        }
        if (at < inf) {
            /* The header (bcp.py, _claim): the counter and the first job at `done`, and the
             * deadline in device ticks, from a stamp taken for this launch. One already past
             * is 1, the past on any clock, so the launch runs exactly one job; one past 64
             * bits is the most, which no clock reaches. */
            GPAP_TRY(stamp());
            const double ticks = at <= now ? 1.0 : (double)c0_ + (at - t0_) * hz_;
            const int64_t deadline =
                ticks >= 9.2e18 ? INT64_MAX : std::max<int64_t>(1, (int64_t)ticks);
            int32_t head[4] = {(int32_t)done, (int32_t)done, 0, 0};
            std::memcpy(&head[2], &deadline, sizeof(deadline));
            GPAP_TRY(g->upload(e->queue_next.ptr, head, sizeof(head)));
        } else {
            GPAP_TRY(e->queue_next.zero());        /* no deadline: every job, as always */
        }
        GPAP_TRY(run(at < inf));                   /* the build that stops, where it must */
        int64_t reached = n;
        if (at < inf) {                            /* the prefix it finished (bcp.py, _claim) */
            int32_t counter = 0;
            GPAP_TRY(g->download(&counter, e->queue_next.ptr, 0, sizeof(counter)));
            reached = std::min<int64_t>(counter, n);
        }
        /* A launch finishes at least one job, the first, which one row alone may take past the
         * deadline: a launch that shows none never ran its claim, and resuming it would loop. */
        if (reached <= done) {
            set_error("a queued launch from job %lld of %lld finished none (its counter read "
                      "%lld): the kernel did not take the header it was given",
                      (long long)done, (long long)n, (long long)reached);
            return GPAP_ERR_KERNEL;
        }
        e->launches++;
        e->queue_launches++;
        e->queue_jobs += reached - done;
        GPAP_TRY(g->download(part.data(), e->queue_sums.ptr, 0, part.size() * sizeof(int64_t)));
        for (size_t i = 0; i < part.size(); ++i) (*sums)[i] += part[i];
        done = reached;
        if (done >= n || callers) break;
    }
    *done_out = done;
    return GPAP_OK;
}

gpap_status QueuedCall::launch(const int32_t *jobs, int64_t n, int32_t L, int8_t *conflict_out,
                               int32_t *implied_out, double seconds_left, int64_t *done_out) {
    gpap_engine *e = e_;
    if (rows_ <= 0 || !jobs || !conflict_out || !done_out || n <= 0 || n > max_jobs_ || L <= 0 ||
        e->K <= 0) {
        set_error("QueuedCall::launch: bad arguments (n=%lld of at most %lld, L=%d, rows=%d%s)",
                  (long long)n, (long long)max_jobs_, L, rows_, done_out ? "" : ", no done_out");
        return GPAP_ERR_ARG;
    }
    *done_out = 0;
    const double t0 = host_seconds();
    const double call_at = t0 + seconds_left;      /* +infinity stays infinity */
    GPAP_TRY(use_ctx(e));
    const int32_t rows = e->K;
    gpap::Gpu *g = e->gpu;
    GPAP_TRY(stage(e, e->queue_dec, jobs, (size_t)n * (size_t)L * sizeof(int32_t)));
    GPAP_TRY(e->queue_conf.reserve(e->mem, (size_t)n));
    GPAP_TRY(e->queue_impl.reserve(e->mem, (size_t)n * sizeof(int32_t)));
    GPAP_TRY(e->queue_sums.reserve(e->mem, (size_t)rows * kQueueRowBytes));
    GPAP_TRY(e->queue_next.reserve(e->mem, 16));

    /* Dirty until the readbacks below show the launches ran to their end: a launch that died
     * half-way leaves rows mid-job, so the next call must copy them, and until a reset a packed
     * readout or recache_flush is refused rather than served from them (abits_diverged). A
     * launch a deadline stopped did run to its end: its rows stop only between jobs. */
    const int32_t clean_prev = e->packed_clean_rows;
    e->packed_clean_rows = 0;
    e->abits_diverged = 1;
    const int wave = e->mode == GPAP_MODE_WAVE ? 1 : 0;
    const std::string key = queue_key(*e->fs, wave, false);
    const std::string key_stop = queue_key(*e->fs, wave, true);
    const int32_t M = e->fs->num_long, NW = e->fs->nw, cap = e->trail_cap;
    std::vector<int64_t> sums;
    int64_t done = 0;
    GPAP_TRY(run_jobs(
        n, call_at,
        [&](bool stop) {
            return g->run((stop ? key_stop : key).c_str(), rows, 1,
                          {buf(e->packed), buf(e->abits), buf(e->queue_dec), buf(e->fs->occ_off),
                           buf(e->fs->occ_mid), buf(e->fs->occ_cls), buf(e->fs->packed_flushed),
                           buf(e->fs->abits_flushed), buf(e->trail), buf(e->queue_next),
                           buf(e->queue_conf), buf(e->queue_impl), buf(e->queue_sums), i32(M),
                           i32(NW), i32(L), i32(cap), i32((int32_t)n), i32(e->fs->shift)});
        },
        &sums, &done));
    e->queue_mode = e->mode;
    GPAP_TRY(g->download(conflict_out, e->queue_conf.ptr, 0, (size_t)done));
    if (implied_out)
        GPAP_TRY(g->download(implied_out, e->queue_impl.ptr, 0, (size_t)done * sizeof(int32_t)));
    for (int32_t r = 0; r < rows; ++r) {
        e->host_ops += sums[(size_t)r * 3];
        e->host_props += sums[(size_t)r * 3 + 1];
        e->host_decs += sums[(size_t)r * 3 + 2];
    }
    e->packed_clean_rows = clean_prev;
    e->abits_diverged = 0;
    last_ = done;                 /* next_block grows from what ran, which a cut makes smaller */
    took_ = host_seconds() - t0;
    *done_out = done;
    return GPAP_OK;
}

gpap_status QueuedCall::launch_probes(const int32_t *lits, int64_t n, int32_t keep_from,
                                      int8_t *verdict_out, double seconds_left, int64_t *done_out,
                                      ProbeWork *work) {
    gpap_engine *e = e_;
    if (!can_mark() || !lits || !verdict_out || !done_out || n <= 0 || n > max_jobs_ ||
        e->K <= 0) {
        set_error("QueuedCall::launch_probes: bad arguments (n=%lld of at most %lld, rows=%d, "
                  "marks %s%s)", (long long)n, (long long)max_jobs_, rows_,
                  mark_ver_ > 0 ? "on" : "off", done_out ? "" : ", no done_out");
        return GPAP_ERR_ARG;
    }
    *done_out = 0;
    const double t0 = host_seconds();
    const double call_at = t0 + seconds_left;
    GPAP_TRY(use_ctx(e));
    const int32_t rows = e->K;
    gpap::Gpu *g = e->gpu;
    if (!e->pack_enabled || keep_from > rows) keep_from = rows;
    if (keep_from < 0) keep_from = 0;
    /* Within queue_call_bytes of one literal a job, which begin took off the budget. */
    GPAP_TRY(stage(e, e->queue_dec, lits, (size_t)n * sizeof(int32_t)));
    GPAP_TRY(e->queue_conf.reserve(e->mem, (size_t)n));
    GPAP_TRY(e->queue_sums.reserve(e->mem, (size_t)rows * kQueueRowBytes));
    GPAP_TRY(e->queue_next.reserve(e->mem, 16));

    /* Dirty until the readbacks show the launches ran to their end, as in launch. */
    const int32_t clean_prev = e->packed_clean_rows;
    e->packed_clean_rows = 0;
    e->abits_diverged = 1;
    const int wave = e->mode == GPAP_MODE_WAVE ? 1 : 0;
    const std::string key = probe_key(*e->fs, wave, false);
    const std::string key_stop = probe_key(*e->fs, wave, true);
    const int32_t M = e->fs->num_long, NW = e->fs->nw, cap = e->trail_cap;
    std::vector<int64_t> sums;
    int64_t done = 0;
    GPAP_TRY(run_jobs(
        n, call_at,
        [&](bool stop) {
            return g->run((stop ? key_stop : key).c_str(), rows, 1,
                          {buf(e->packed), buf(e->abits), buf(e->queue_dec), buf(e->fs->occ_off),
                           buf(e->fs->occ_mid), buf(e->fs->occ_cls), buf(e->fs->packed_flushed),
                           buf(e->fs->abits_flushed), buf(e->trail), buf(e->queue_next),
                           buf(e->queue_conf), buf(e->queue_sums), buf(e->probe_marks), i32(M),
                           i32(NW), i32(cap), i32((int32_t)n), i32(mark_ver_),
                           i32(keep_from), i32(e->fs->shift)});
        },
        &sums, &done));
    e->queue_mode = e->mode;
    GPAP_TRY(g->download(verdict_out, e->queue_conf.ptr, 0, (size_t)done));
    ProbeWork w;
    for (int32_t r = 0; r < rows; ++r) {
        e->host_ops += sums[(size_t)r * 3];
        e->host_props += sums[(size_t)r * 3 + 1];
        e->host_decs += sums[(size_t)r * 3 + 2];
        const int kept = r >= keep_from ? 1 : 0;
        w.ops[kept] += sums[(size_t)r * 3];
        w.run[kept] += sums[(size_t)r * 3 + 2];
    }
    if (work) *work = w;
    e->packed_clean_rows = clean_prev;
    e->abits_diverged = 0;
    last_ = done;
    took_ = host_seconds() - t0;
    *done_out = done;
    return GPAP_OK;
}

bool QueuedCall::can_vivify() const {
    gpap_engine *e = e_;
    const int wave = e->mode == GPAP_MODE_WAVE ? 1 : 0;
    /* The build that stops as well, where the call's launches stop themselves (run_jobs). */
    return rows_ > 0 && e->gpu->has_kernel(vivify_key("vivify", *e->fs, wave, false).c_str()) &&
           (!stop_ || e->gpu->has_kernel(vivify_key("vivify", *e->fs, wave, true).c_str()));
}

gpap_status QueuedCall::launch_vivify(const int32_t *jobs, int64_t n, int32_t L, int8_t *keep_out,
                                      int64_t *assumed_out, int32_t window, int32_t stamp,
                                      double seconds_left, int64_t *done_out) {
    gpap_engine *e = e_;
    if (!can_vivify() || !jobs || !keep_out || !done_out || n <= 0 || n > max_jobs_ || L <= 0 ||
        e->K <= 0) {
        set_error("QueuedCall::launch_vivify: bad arguments (n=%lld of at most %lld, L=%d, "
                  "rows=%d, vivify kernel %s%s)", (long long)n, (long long)max_jobs_, L, rows_,
                  rows_ > 0 && can_vivify() ? "present" : "absent",
                  done_out ? "" : ", no done_out");
        return GPAP_ERR_ARG;
    }
    *done_out = 0;
    const double t0 = host_seconds();
    const double call_at = t0 + seconds_left;      /* +infinity stays infinity */
    GPAP_TRY(use_ctx(e));
    const int32_t rows = e->K;
    gpap::Gpu *g = e->gpu;
    /* The jobs and the keep flags are within what begin took off the budget: queue_call_bytes
     * for the matrix, the caller's extra_bytes for the flags. */
    GPAP_TRY(stage(e, e->queue_dec, jobs, (size_t)n * (size_t)L * sizeof(int32_t)));
    GPAP_TRY(e->queue_keep.reserve(e->mem, (size_t)n * (size_t)L));
    GPAP_TRY(e->queue_sums.reserve(e->mem, (size_t)rows * kQueueRowBytes));
    GPAP_TRY(e->queue_next.reserve(e->mem, 16));

    /* Dirty until the readbacks show the launches ran to their end, as in launch. */
    const int32_t clean_prev = e->packed_clean_rows;
    e->packed_clean_rows = 0;
    e->abits_diverged = 1;
    const int wave = e->mode == GPAP_MODE_WAVE ? 1 : 0;
    const int32_t M = e->fs->num_long, NW = e->fs->nw, cap = e->trail_cap;
    /* The windowed kernel takes two rows a program (work and base): half the programs. With
     * one row, all a tight limit may leave, the walk runs, and so it does where every clause of
     * the launch fits one window, which leaves nothing to share: its flags are the windowed
     * kernel's. window < 0: the prefix rule (_bcp_vivify_prefix_kernel), the walk's arguments.
     * A kernel the plug lacks is refused by name, never replaced by another. */
    const bool win = window > 0 && L > window && rows >= 2;
    const char *family = win ? "vivify_win" : window < 0 ? "vivify_prefix" : "vivify";
    const std::string key = vivify_key(family, *e->fs, wave, false);
    const std::string key_stop = vivify_key(family, *e->fs, wave, true);
    if (!g->has_kernel(key.c_str()) || (stop_ && !g->has_kernel(key_stop.c_str()))) {
        set_error("kernel '%s' is not part of the %s backend", family, g->backend());
        e->packed_clean_rows = clean_prev;
        e->abits_diverged = 0;
        return GPAP_ERR_KERNEL;
    }
    const int32_t programs = win ? rows / 2 : rows;
    /* Where nothing was ever marked the marks are no buffer, which a kernel given stamp 0 does
     * not read; so is a formula's with no clause to mark. */
    if (!e->fs->clause_marks.ptr) stamp = 0;
    std::vector<int64_t> sums;
    int64_t done = 0;
    GPAP_TRY(run_jobs(
        n, call_at,
        [&](bool stop) {
            const char *k = (stop ? key_stop : key).c_str();
            if (win)
                return g->run(k, programs, 1,
                              {buf(e->packed), buf(e->abits), buf(e->queue_dec),
                               buf(e->fs->occ_off), buf(e->fs->occ_mid), buf(e->fs->occ_cls),
                               buf(e->fs->packed_flushed), buf(e->fs->abits_flushed),
                               buf(e->trail), buf(e->queue_next), buf(e->queue_keep),
                               buf(e->queue_sums), buf(e->fs->clause_marks), i32(M), i32(NW),
                               i32(L), i32(cap), i32((int32_t)n), i32(window), i32(stamp),
                               i32(e->fs->shift)});
            return g->run(k, programs, 1,
                          {buf(e->packed), buf(e->abits), buf(e->queue_dec), buf(e->fs->occ_off),
                           buf(e->fs->occ_mid), buf(e->fs->occ_cls), buf(e->fs->packed_flushed),
                           buf(e->fs->abits_flushed), buf(e->trail), buf(e->queue_next),
                           buf(e->queue_keep), buf(e->queue_sums), buf(e->fs->clause_marks),
                           i32(M), i32(NW), i32(L), i32(cap), i32((int32_t)n), i32(stamp),
                           i32(e->fs->shift)});
        },
        &sums, &done));
    e->queue_mode = e->mode;
    GPAP_TRY(g->download(keep_out, e->queue_keep.ptr, 0, (size_t)done * (size_t)L));
    /* The programs' sums: a windowed launch writes half the rows', and the rest are not its. */
    int64_t assumed = 0;
    for (int32_t r = 0; r < programs; ++r) {
        e->host_ops += sums[(size_t)r * 3];
        e->host_props += sums[(size_t)r * 3 + 1];
        assumed += sums[(size_t)r * 3 + 2];
    }
    e->host_decs += assumed;
    if (assumed_out) *assumed_out += assumed;
    e->packed_clean_rows = clean_prev;
    e->abits_diverged = 0;
    last_ = done;                 /* next_block grows from what ran, which a cut makes smaller */
    took_ = host_seconds() - t0;
    *done_out = done;
    return GPAP_OK;
}

QueuedCall::~QueuedCall() {
    gpap_engine *e = e_;
    if (rows_ <= 0 || !e) return;
    e->queued_call = 0;
    if (!e->gpu) return;
    e->gpu->make_current();
    for (DevBuf *b : {&e->queue_dec, &e->queue_next, &e->queue_conf, &e->queue_impl,
                      &e->queue_sums, &e->fold_dec, &e->probe_marks, &e->queue_keep})
        b->release();
    if (e->auto_mode && e->K > 0) e->mode = resolve_mode(e, e->K);   /* as gpap_engine_reset */
}

}  // namespace gpap

extern "C" void gpap_engine_queue_stats(const gpap_engine *e, int64_t *launches_out,
                                        int64_t *jobs_out, gpap_mode *mode_out) {
    if (launches_out) *launches_out = e ? e->queue_launches : 0;
    if (jobs_out) *jobs_out = e ? e->queue_jobs : 0;
    if (mode_out) *mode_out = e ? e->queue_mode : GPAP_MODE_AUTO;
}

/* Selections and readout live in readout.cpp; these helpers are shared with it. */
namespace gpap {
gpap_status engine_use_ctx(gpap_engine *e) { return use_ctx(e); }

gpap_mode dispatch_mode(gpap_engine *e, int32_t K) {
    /* A device that cannot form a WAVE work group runs SCALAR; a pin is honoured instead, and
     * fails at the launch with a message that says so. */
    if (!e->gpu->has_kernel(fixpoint_key("fixpoint", *e->fs, 1).c_str())) return GPAP_MODE_SCALAR;
    return dispatch_wave(*e->gpu, e->fs->num_clauses, K) ? GPAP_MODE_WAVE : GPAP_MODE_SCALAR;
}

gpap_status engine_require_trajectory(gpap_engine *e) {
    const std::string key = traj_key(*e->fs, 0, 0, 0);
    if (e->gpu->has_kernel(key.c_str())) return GPAP_OK;
    set_error("kernel '%s' is not part of the %s backend, which cannot sample. Use "
              "GPAP_BACKEND=cuda for it", key.c_str(), e->gpu->backend());
    return GPAP_ERR_KERNEL;
}

/* What every bound counts besides the rows and the caller's own buffers: what a call may still
 * allocate once it is sized. Keep in step with what readout.cpp, the sampler and the plugs grow
 * after sizing: tests/engine/test_mem_limit.py runs every entry point under a limit just above
 * one row, and under a small default budget, and fails on a byte this misses. */
struct LaterBytes {
    int64_t list_row = 4;              /* each slot's selected-row list (Selection::rows) */
    int64_t flags_row = 1;             /* soundness flags (gpap_check_sound, staging_b) */
    int64_t view_row = 4;              /* an OpenCL plug's copy of a row list from an offset */
    int64_t slice = 0;                 /* the smallest readout slices' largest (staging_b) */
    int64_t cols = 0;                  /* column lists and the trajectory order (staging_a) */
    int64_t masks = 0;                 /* the sampler's two pair masks */
    int64_t params = 4096;             /* an OpenCL plug's parameter blocks */
    int64_t per_row() const { return list_row * GPAP_SLOTS + flags_row + view_row; }
    int64_t once() const { return slice + cols + masks + params; }
};
static LaterBytes exact_terms(const gpap_engine *e) {
    LaterBytes t;
    t.slice = readout_reserve(e->fs->num_vars);
    t.cols = 8ll * e->fs->num_vars;
    t.masks = 2ll * 4 * e->fs->nw;
    return t;
}

/* Why no row fits, in the terms of the bound that left none. */
static void no_row_message(const gpap_engine *e, const SizeRequest &r, const Sizing &s,
                           const MemState &acct) {
    char a[32], b[32], c[32], d[32];
    const char *dev = mem_account_name(e->mem.account);
    if (s.bound == GPAP_BOUND_BUFFER) {
        /* A piece holds whole rows, so a row of either kind must fit one buffer. */
        set_error("not even one row fits on %s: one row's widest buffer is %s, past the %s the "
                  "device allows in one buffer", dev,
                  fmt_bytes(std::max(r.widest_whole, r.widest_state), a),
                  fmt_bytes(r.max_buffer, b));
        return;
    }
    const int64_t fixed = r.fixed + (s.bound == GPAP_BOUND_MEMORY ? r.memory_fixed : 0);
    /* The default budget's rule is mem_budget's (calibrate.cpp): say what it is taken of. */
    char memory[160], rsv[32];
    std::snprintf(memory, sizeof memory,
                  e->dev->mem_source == GpuMemory::DEVICE
                      ? "the default budget, the device's free memory less the memory reserve of "
                        "%s,"
                      : "the default budget, a share of the device's total memory less the "
                        "memory reserve of %s (its free memory cannot be measured),",
                  fmt_bytes(acct.reserve, rsv));
    if (s.bound == GPAP_BOUND_LIMIT) {
        char f[32];
        set_error("not even one row fits on %s: a row of this formula needs %s, and the memory "
                  "limit of %s (%s) leaves %s beside the %s GPAP holds there and the %s this "
                  "call takes once. Raise the limit, or trim or free another engine",
                  dev, fmt_bytes(s.per_row, a), fmt_bytes(acct.limit, b),
                  acct.source == GPAP_LIMIT_ENV ? "GPAP_MEM_LIMIT" : "gpap_set_mem_limit",
                  fmt_bytes(s.left, c), fmt_bytes(std::max<int64_t>(r.held_other, 0), d),
                  fmt_bytes(fixed, f));
        return;
    }
    /* gpap_set_mem_reserve sets an account's reserve: a host's plug has none (mem_host_reserve). */
    const char *lower =
        e->mem.account ? ". Lower the reserve (GPAP_MEM_RESERVE, gpap_set_mem_reserve) or free "
                         "memory; GPAP_VRAM_BUDGET_MIB caps the budget, where set"
                       : ". Lower the reserve (GPAP_MEM_RESERVE) or free memory; "
                         "GPAP_VRAM_BUDGET_MIB caps the budget, where set";
    set_error("not even one row fits on %s: a row of this formula needs %s, and %s leaves %s "
              "beside the %s this call takes once%s", dev, fmt_bytes(s.per_row, a),
              s.bound == GPAP_BOUND_GRANT ? "the host's grant" : memory, fmt_bytes(s.left, b),
              fmt_bytes(fixed, c), s.bound == GPAP_BOUND_MEMORY ? lower : "");
}

int32_t engine_batch(gpap_engine *e, int64_t extra_row_bytes, int32_t cap,
                     int64_t reserve_bytes, bool extra_in_staging) {
    e->bound = GPAP_BOUND_NONE;
    e->refit_next = false;                    /* each sizing decides its own call's refit */
    GpuMemory m;
    e->sizing_status = use_ctx(e);
    if (e->sizing_status == GPAP_OK) e->sizing_status = e->gpu->memory(&m);
    if (e->sizing_status != GPAP_OK) return 0;                   /* the plug said why */
    MemState acct;
    e->sizing_status = mem_state(e->mem.account, &acct);
    /* An engine on a host's plug has no account. Free memory it measures, or a total, is the
     * device's and not GPAP's, so it keeps the reserve as GPAP's own engines do; a GRANT is
     * what the host counted for GPAP, and keeps none. */
    if (e->sizing_status == GPAP_OK && !e->mem.account && m.source != GpuMemory::GRANT)
        e->sizing_status = mem_host_reserve(m.total, &acct.reserve);
    if (e->sizing_status != GPAP_OK) return 0;        /* a malformed limit or reserve */
    /* The rows this call reuses: a grow frees them before it allocates, so a new batch never
     * needs these bytes and its own at once. Counted back where `free` excludes them (DEVICE,
     * GRANT) and against the ledger for a limit, never on an unmeasured total, which never took
     * them out: the batch is then a function of the formula and the card, not of the engine's
     * call history. */
    const int64_t own = row_buffers_held(e);
    /* Under the default budget nothing is refit, so the engine's other row-kind buffers (its
     * staging and selection lists) are reused as well: counted back like the rows, so a call
     * shaped like the last one sizes the batch the last one did. */
    const bool keeps = !exact_sizing(e);
    const int64_t staging = keeps ? std::max<int64_t>(e->mem.rows - own, 0) : 0;
    SizeRequest r;
    r.total = m.total;
    r.limit = acct.limit;
    r.held_other = (e->mem.account ? acct.held : engine_held(e)) - own;
    const LaterBytes later = exact_terms(e);
    r.per_row = engine_row_bytes(e) + extra_row_bytes + later.per_row();
    r.fixed = reserve_bytes + later.once();
    r.cap = cap == 0 ? default_k_cap(*e->gpu) : cap;
    r.max_buffer = m.max_buffer;
    /* Each per-row buffer holds the batch's rows, so the widest one meets the device's
     * one-buffer limit first. The packed words and the trail (ensure_state's row buffers) may
     * span the plug's pieces; the bitmap, the caller's per-row buffers and the engine's flags,
     * counters and lists (4 bytes a row at most) are each one buffer. */
    r.widest_state =
        std::max<int64_t>({4ll * e->fs->pw() * e->fs->num_long, 4ll * e->trail_cap, 1});
    r.widest_whole = std::max<int64_t>({extra_row_bytes, 4ll * e->fs->nw, 4});
    r.pieces = std::max<int32_t>(m.max_pieces, 1);
    switch (m.source) {
        case GpuMemory::DEVICE:
            r.memory = mem_budget(m.free + own + staging, acct.reserve, 1);
            break;
        case GpuMemory::GRANT: r.grant = m.free + own; break;
        default:
            /* A total stands in for free memory, unless a limit does: less what GPAP's other
             * engines hold there, which CUDA's measured free memory already leaves out, so two
             * engines never both plan on the whole device. Not this engine's own buffers: its
             * staging and selection lists grow with use, and a lone engine's batch stays a
             * function of the formula and the card, as it was. */
            if (r.limit <= 0) {
                const int64_t others = e->mem.account ? acct.held - engine_held(e) : 0;
                r.memory = mem_budget(std::max<int64_t>(m.free - others, 0), acct.reserve,
                                      kTotalShare);
            }
            break;
    }
    /* A readout slice beside the rows, under the default budget: a sixteenth of it, at most a
     * whole slice. exact_terms counts the smallest slice, which a limit's tight room relies on;
     * under the default budget a batch that fills it would read a (rows, 2N) readout 32 rows at
     * a time, half as slow again on a large formula (docs/findings/MEMORY_FINDINGS.md §10). */
    if (r.memory >= 0) {
        const int64_t slice = std::min<int64_t>(r.memory / 16, (int64_t)kReadoutSliceBytes);
        r.memory_fixed = std::max<int64_t>(slice - later.slice, 0);
    }
    Sizing s = size_rows(r);
    /* Under the default budget nothing is refit, so the engine keeps every buffer it holds,
     * and on a measured device the budget counted them all back. The bytes the call still
     * allocates are what it needs past what each kind holds, the row state and the rest apart:
     * rows cannot grow into a staging buffer a wider call left, and a smaller batch's own
     * buffers cannot spend the rows it keeps. Where that passes the room left, the batch is cut
     * until it fits. A margin under a sixteenth of what the engine holds, or a quarter of the
     * reserve, is left alone: the sizing counts some buffers a call never takes, it stays
     * inside the guard's slack, and a batch that moves by a few rows from call to call does not
     * flip between sizes. Where not even one row fits beside what is held, the next reset gives
     * the kept rows back instead (refit_next, which a declining queue puts back as its chunk
     * sizing left it). Not on an unmeasured total (OpenCL): there the batch stays a function of
     * the formula and the card, and the share's margin covers what a call keeps. */
    if (keeps && m.source == GpuMemory::DEVICE && s.rows > 0 && e->mem.rows > 0) {
        const int64_t state_row = engine_row_bytes(e);
        const int64_t room = r.memory - own - staging;
        /* No margin where GPAP_VRAM_BUDGET_MIB set the budget: the cap is a ceiling. */
        const int64_t vram_cap = mem_budget_cap();
        const int64_t margin = vram_cap > 0 && r.memory >= vram_cap
                                   ? 0
                                   : std::min(e->mem.rows / 16,
                                              std::max<int64_t>(acct.reserve, 0) / 4);
        /* Each held buffer counts back only for its own use (exact_terms' parts): staging_a for
         * the caller's per-row matrix (where the caller stages it there; the queue's is its own)
         * and the column lists, staging_b for the readout slice and the soundness flags, each
         * slot's list for its rows. The rest is counted in full. */
        const int64_t rest_once = r.fixed - later.slice - later.cols;
        const int64_t staged_row = extra_in_staging ? extra_row_bytes : 0;
        const int64_t own_row = extra_row_bytes - staged_row;
        auto beside = [&](int64_t k) {
            int64_t n = std::max<int64_t>(k * staged_row + later.cols -
                                              (int64_t)e->staging_a.bytes, 0) +
                        k * own_row +
                        std::max<int64_t>(later.slice + r.memory_fixed + k * later.flags_row -
                                              (int64_t)e->staging_b.bytes, 0) +
                        k * later.view_row + rest_once;
            for (const Selection &sel : e->slots)
                n += std::max<int64_t>(k * later.list_row - (int64_t)sel.rows.bytes, 0);
            return n;
        };
        auto need = [&](int64_t k) { return std::max<int64_t>(k * state_row - own, 0) + beside(k); };
        /* After a refit the rows the engine keeps come back, and only the staging stays. */
        auto need_refit = [&](int64_t k) { return k * state_row + beside(k); };
        const int64_t once = r.fixed + r.memory_fixed;
        if (need(s.rows) > room + margin) {
            const bool refit = need(1) > room;
            if (refit) e->refit_next = true;
            const int64_t give = refit ? own : 0;        /* what the refit frees for the call */
            auto fits = [&](int64_t k) { return (refit ? need_refit(k) : need(k)) <= room + give; };
            if (!fits(s.rows)) {                     /* after a refit the batch usually fits */
                int64_t lo = 0, hi = s.rows;         /* fits(lo) or lo == 0, and not fits(hi) */
                while (hi - lo > 1) {
                    const int64_t mid = lo + (hi - lo) / 2;
                    (fits(mid) ? lo : hi) = mid;
                }
                s.rows = lo;                                 /* 0: not even one row fits */
                s.bound = GPAP_BOUND_MEMORY;
                if (s.rows == 0) {
                    s.left = std::max<int64_t>(room + give - once, 0);
                    e->refit_next = false;                   /* the call fails: no reset */
                }
            }
        }
    }
    e->bound = s.bound;
    if (s.rows <= 0) {
        no_row_message(e, r, s, acct);
        e->sizing_status = GPAP_ERR_MEMORY;
        return 0;
    }
    return (int32_t)s.rows;
}

int64_t engine_transient_room(gpap_engine *e, int64_t reuse) {
    int64_t room = INT64_MAX;
    MemState acct;
    const bool known = e->mem.account && mem_state(e->mem.account, &acct) == GPAP_OK;
    if (known && acct.limit > 0) room = std::max<int64_t>(acct.limit - acct.held + reuse, 0);
    GpuMemory m;
    const std::string before = get_error();
    if (e->gpu->memory(&m) != GPAP_OK) {     /* the readout goes on: leave the last error as it was */
        set_error("%s", before.c_str());
        return room;
    }
    if (m.source == GpuMemory::GRANT) return std::min(room, std::max<int64_t>(m.free + reuse, 0));
    /* On a measured device, what the reserve leaves of free memory now, less the margin
     * engine_batch's cut may already have taken from it (a sixteenth of what the engine holds,
     * at most a quarter of the reserve); an unmeasured total (OpenCL) has its share's margin
     * instead. Under GPAP_VRAM_BUDGET_MIB, which caps what a call takes rather than what is
     * free, also the cap less every row-kind buffer the engine holds: the call's rows and what
     * it took since it was sized. */
    if (m.source == GpuMemory::DEVICE) {        /* the reserve unknown: the smallest slice */
        const int64_t slack = std::min(e->mem.rows / 16, std::max<int64_t>(acct.reserve, 0) / 4);
        const int64_t left = known ? mem_budget(m.free + reuse, acct.reserve - slack, 1) : 0;
        room = std::min(room, std::max<int64_t>(left, 0));
    }
    if (const int64_t cap = mem_budget_cap())
        room = std::min(room, std::max<int64_t>(cap - e->mem.rows + reuse, 0));
    return room;
}

/* Refuse a packed-derived readout after a CLEAN launch: it would answer from the restored
 * baseline. gpap_packed_rows is unguarded; the identity gate checks the restore with it. */
gpap_status engine_reject_if_packed_is_baseline(gpap_engine *e, const char *what) {
    if (!e || !e->abits_diverged) return GPAP_OK;
    set_error("%s: the last launch was gpap_engine_apply_clean, which restored the packed state "
              "to the baseline — this readout would describe the baseline, not the fixpoint. Use "
              "gpap_engine_apply (the plain kernel) when you need the packed state afterwards.",
              what);
    return GPAP_ERR_ARG;
}
gpap_status engine_stage(gpap_engine *e, DevBuf &dst, const void *host, size_t n) {
    return stage(e, dst, host, n);
}
gpap_status engine_ensure_rows(gpap_engine *e, int32_t slot) { return ensure_rows(e, slot); }
size_t engine_readout_slice_bytes() { return kReadoutSliceBytes; }
int64_t readout_floor_rows(int64_t per_row) {
    const int64_t p = std::max<int64_t>(per_row, 1);
    const int64_t bytes = (int64_t)kReadoutSliceBytes;
    return 32 * p <= bytes ? 32 : std::max<int64_t>(4, bytes / p / 4 * 4);
}
}  // namespace gpap

extern "C" gpap_status gpap_counters_get(gpap_engine *e, gpap_counters *out) {
    if (!e || !out) return GPAP_ERR_ARG;
    GPAP_TRY(use_ctx(e));
    int64_t v[3] = {0, 0, 0};
    GPAP_TRY(e->gpu->download(&v[0], e->acc_ops.ptr, 0, sizeof(int64_t)));
    GPAP_TRY(e->gpu->download(&v[1], e->acc_props.ptr, 0, sizeof(int64_t)));
    GPAP_TRY(e->gpu->download(&v[2], e->acc_decs.ptr, 0, sizeof(int64_t)));
    out->ops = v[0] + e->host_ops;          /* the queued launches' sums live on the host */
    out->props = v[1] + e->host_props;
    out->decs = v[2] + e->host_decs;
    out->launches = e->launches;
    return GPAP_OK;
}

extern "C" void gpap_engine_reset_stats(const gpap_engine *e, int64_t *full_out,
                                        int64_t *lite_out) {
    if (full_out) *full_out = e ? e->resets_full : 0;
    if (lite_out) *lite_out = e ? e->resets_lite : 0;
}

extern "C" void gpap_counters_reset(gpap_engine *e) {
    if (!e) return;
    e->gpu->make_current();
    e->acc_ops.zero();
    e->acc_props.zero();
    e->acc_decs.zero();
    e->host_ops = e->host_props = e->host_decs = 0;
    e->launches = 0;
}
