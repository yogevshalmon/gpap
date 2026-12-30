/* Combinatorial probing: BCP every k-subset of a literal set, within a budget — the primitive
 * behind failed-literal detection, entailed-clause mining, backbone extraction and lookahead
 * scoring. Entry point 1 is the machinery underneath; what lives here rather than in every
 * caller is the enumeration, the chunking and the budget, under two rules.
 * (1) The ceiling must PRECEDE the enumeration: checked after materializing the candidate list
 * it protects nothing, since at pool = "all free literals" of an unrolled circuit that array is
 * ~1e11 tuples. The count is computed exactly and compared first, and generation is PAGED.
 * (2) `exhausted` is a PROOF, so `total` must be exact — a sweep that probed everything licenses
 * "no entailed clause of this width exists (that BCP can see)" and one that stopped short
 * licenses nothing, which is why distinct_vars is counted with an elementary-symmetric DP.
 * Generation stays on the host, one chunk at a time from (pool, k, first) — the interface a
 * device-side unranking kernel would implement. Not the bottleneck; measure first. */
#include "gpap_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using gpap::dimacs_from_lit_index;
using gpap::set_error;

namespace {

constexpr int64_t kInfinite = std::numeric_limits<int64_t>::max();

/* Saturating: a candidate count that wrapped would compare BELOW the ceiling. */
int64_t sat_add(int64_t a, int64_t b) {
    if (a >= kInfinite - b) return kInfinite;
    return a + b;
}
int64_t sat_mul(int64_t a, int64_t b) {
    if (a == 0 || b == 0) return 0;
    if (a > kInfinite / b) return kInfinite;
    return a * b;
}

/* How many k-subsets of `pool` there are, EXACTLY, without generating any. Without distinct_vars
 * that is C(P, k); with it, the elementary symmetric polynomial e_k over how many literals of
 * each variable the pool holds. A two-sided pool gives C(v,k)*2^k, but one-sided ones exist. */
int64_t count_candidates(const std::vector<int32_t> &pool, int32_t k, bool distinct_vars,
                         int32_t num_vars) {
    const int64_t P = static_cast<int64_t>(pool.size());
    if (k <= 0 || P < k) return 0;
    if (!distinct_vars || k == 1) {
        if (k == 1) return P;
        int64_t c = 1;                                   /* C(P, k), saturating */
        for (int64_t i = 0; i < k; ++i) {
            c = sat_mul(c, P - i);
            if (c == kInfinite) return kInfinite;
            c /= (i + 1);
        }
        return c;
    }
    /* multiplicity per variable, then e_k over the multiplicities */
    std::vector<int32_t> mult(static_cast<size_t>(num_vars), 0);
    for (int32_t l : pool) mult[static_cast<size_t>(l / 2)] += 1;
    std::vector<int64_t> e(static_cast<size_t>(k) + 1, 0);
    e[0] = 1;
    for (int32_t m : mult) {
        if (m == 0) continue;
        for (int32_t j = k; j >= 1; --j)
            e[static_cast<size_t>(j)] = sat_add(e[static_cast<size_t>(j)],
                                                sat_mul(e[static_cast<size_t>(j) - 1], m));
    }
    return e[static_cast<size_t>(k)];
}

/* Lexicographic k-combinations of POOL POSITIONS, filtered and paged, in the order the numpy
 * reference enumerates, so a port can be gated on the identical clause SET. `next_chunk` writes
 * up to `want` tuples and returns how many; 0 means finished. */
class Combinations {
  public:
    Combinations(const std::vector<int32_t> &pool, int32_t k, bool distinct_vars)
        : pool_(pool), k_(k), distinct_(distinct_vars), idx_(static_cast<size_t>(k), 0) {
        for (int32_t j = 0; j < k_; ++j) idx_[static_cast<size_t>(j)] = j;
        done_ = static_cast<int64_t>(pool_.size()) < k_;
    }

    int64_t next_chunk(std::vector<int32_t> &out, int64_t want) {
        out.clear();
        int64_t n = 0;
        while (n < want && !done_) {
            if (!distinct_ || distinct_vars_ok()) {
                for (int32_t j = 0; j < k_; ++j) out.push_back(pool_[idx_[static_cast<size_t>(j)]]);
                ++n;
            }
            advance();
        }
        return n;
    }

  private:
    bool distinct_vars_ok() const {
        for (int32_t a = 0; a < k_; ++a)
            for (int32_t b = a + 1; b < k_; ++b)
                if (pool_[idx_[static_cast<size_t>(a)]] / 2 == pool_[idx_[static_cast<size_t>(b)]] / 2)
                    return false;
        return true;
    }
    void advance() {
        const int64_t P = static_cast<int64_t>(pool_.size());
        int32_t j = k_ - 1;
        while (j >= 0 && idx_[static_cast<size_t>(j)] == P - k_ + j) --j;
        if (j < 0) { done_ = true; return; }
        ++idx_[static_cast<size_t>(j)];
        for (int32_t t = j + 1; t < k_; ++t)
            idx_[static_cast<size_t>(t)] = idx_[static_cast<size_t>(t) - 1] + 1;
    }

    const std::vector<int32_t> &pool_;
    int32_t k_;
    bool distinct_;
    std::vector<int64_t> idx_;
    bool done_ = false;
};

const gpap_probe_options kDefaults = {};   /* every field's default IS 0 — see the header */

}  // namespace

/* gpap_internal.hpp says what it sizes. */
int32_t gpap::probe_batch(gpap_engine *e, int32_t k, int64_t n_tuples, int32_t requested) {
    if (requested > 0) {
        e->bound = GPAP_BOUND_PIN;
        return static_cast<int32_t>(std::min<int64_t>(requested, n_tuples));
    }
    const int32_t b =
        gpap::engine_batch(e, static_cast<int64_t>(sizeof(int32_t)) * std::max(k, 1), 0);
    if (b <= 0) return 0;
    if (n_tuples < b) e->bound = GPAP_BOUND_WORK;
    return static_cast<int32_t>(std::max<int64_t>(1, std::min<int64_t>(b, n_tuples)));
}

namespace {

/* Append the conflicting tuples of one launch to `out`, in launch order. No redundancy filter,
 * on purpose: redundancy is a property of a CLAUSE against a FORMULA (gpap.mining's job). */
void append_conflicts(const std::vector<int32_t> &tuples, const std::vector<int8_t> &flags,
                      int64_t rows, int32_t k, gpap_probe *out) {
    for (int64_t r = 0; r < rows; ++r) {
        if (!flags[static_cast<size_t>(r)]) continue;
        for (int32_t j = 0; j < k; ++j)
            out->conflicts.push_back(
                dimacs_from_lit_index(tuples[static_cast<size_t>(r) * static_cast<size_t>(k) + j]));
        out->stats.conflicts += 1;
    }
}

/* Run one chunk of materialized tuples, appending conflicts to `out`. `keep` is the rows of the
 * sweep's first chunk, which a short last chunk keeps (gpap::engine_reset_keeping). */
gpap_status probe_chunk(gpap_engine *e, const std::vector<int32_t> &tuples, int32_t k,
                        int32_t keep, std::vector<int8_t> &flags, gpap_probe *out) {
    const int32_t rows = static_cast<int32_t>(tuples.size() / static_cast<size_t>(k));
    if (rows == 0) return GPAP_OK;
    /* reset-LITE after chunk 1: the CLEAN launch restores its own rows, so only abits and flags
     * are rebuilt (CLEAN_MODE_FINDINGS.md) */
    GPAP_TRY(gpap::engine_reset_keeping(e, rows, keep));
    GPAP_TRY(gpap_engine_apply_clean(e, tuples.data(), k));
    flags.resize(static_cast<size_t>(rows));
    GPAP_TRY(gpap_flags(e, nullptr, flags.data(), rows));
    append_conflicts(tuples, flags, rows, k, out);
    return GPAP_OK;
}

/* A sweep's clock: seconds since it began. */
class Stopwatch {
  public:
    double seconds() const {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
    }

  private:
    std::chrono::steady_clock::time_point t0_ = std::chrono::steady_clock::now();
};

/* In chunks of `batch` tuples: a reset and one CLEAN launch per chunk (probe_chunk). */
template <typename NextChunk>
gpap_status sweep_in_chunks(gpap_engine *e, int32_t k, int64_t limit, int32_t batch,
                            const gpap_probe_options &o, const Stopwatch &clock, NextChunk &next,
                            gpap_probe *out) {
    std::vector<int32_t> chunk;
    std::vector<int8_t> flags;
    const int32_t keep = static_cast<int32_t>(std::min<int64_t>(batch, limit));
    while (out->stats.probed < limit) {
        /* Checked BETWEEN chunks: abandoning one mid-flight leaves row state half-written. */
        if (o.seconds > 0.0 && clock.seconds() > o.seconds) {
            out->stats.stop = GPAP_PROBE_DEADLINE;
            break;
        }
        const int64_t want = std::min<int64_t>(batch, limit - out->stats.probed);
        const int64_t got = next(chunk, want);
        if (got == 0) break;
        GPAP_TRY(probe_chunk(e, chunk, k, keep, flags, out));
        out->stats.probed += got;
    }
    return GPAP_OK;
}

/* On the queue: a launch takes a block of tuples over the call's few rows, and a row takes its
 * next tuple as it finishes one, so no row waits for the block's deepest probe and nothing is
 * reset between tuples (QueuedCall::launch). The tuples go out in enumeration order and their
 * flags come back in it, so the conflicts are appended exactly as the chunk loop appends them.
 * Where the call's launches stop themselves, the deadline stops the block's launch inside, and
 * the tuples it finished, a prefix, are the sweep's last; elsewhere it is checked between
 * launches, which the block rule keeps short.
 * The block's matrix is filled a slice of literals at a time (kQueueHostSliceLits;
 * queue_blocks.hpp says why). Each slice is copied whole into the sized matrix; a push_back per
 * literal is slower, and on fast formulas the host's share of a launch is large enough to show
 * it (PROBE_QUEUE_FINDINGS.md §13). */
template <typename NextChunk>
gpap_status sweep_on_queue(gpap::QueuedCall &q, int32_t k, int64_t limit,
                           const gpap_probe_options &o, const Stopwatch &clock, NextChunk &next,
                           gpap_probe *out) {
    /* At least one tuple a block, however wide, as the checks take one set: queue_call_bytes
     * budgets one, and a block of none would end the sweep as if it were done. */
    const int64_t max_block = std::max<int64_t>(1, gpap::kQueueMaxLits / std::max(k, 1));
    const int64_t slice = std::max<int64_t>(1, gpap::kQueueHostSliceLits / std::max(k, 1));
    std::vector<int32_t> piece;
    std::vector<int32_t> jobs;
    std::vector<int8_t> flags;
    const double inf = std::numeric_limits<double>::infinity();
    while (out->stats.probed < limit) {
        /* Checked before every launch, as between chunks. */
        if (o.seconds > 0.0 && clock.seconds() > o.seconds) {
            out->stats.stop = GPAP_PROBE_DEADLINE;
            break;
        }
        const double left = o.seconds > 0.0 ? o.seconds - clock.seconds() : inf;
        const int64_t want = std::min({q.next_block(left), max_block, limit - out->stats.probed});
        /* A launch that stops itself bounds its time on the device, not the host's time to fill
         * its block, which for a whole block can pass a near deadline before the launch: the
         * fill stops once half the time left has passed, so the launch has the other half. */
        const double fill_until = o.seconds > 0.0 ? clock.seconds() + 0.5 * left : inf;
        /* Reserved, not sized: sizing writes the whole block before the fill, as long as a
         * fill, and a budget cuts the fill short; each slice sizes its own rows instead. */
        jobs.clear();
        jobs.reserve(static_cast<size_t>(want) * static_cast<size_t>(k));
        int64_t got = 0;
        while (got < want) {   /* a source returns fewer than asked only when it runs out */
            if (got > 0 && clock.seconds() > fill_until) break;
            const int64_t g = next(piece, std::min(slice, want - got));
            if (g == 0) break;
            jobs.resize(static_cast<size_t>(got + g) * static_cast<size_t>(k));
            std::copy(piece.begin(), piece.end(),
                      jobs.begin() + static_cast<std::ptrdiff_t>(got) * k);
            got += g;
        }
        if (got == 0) break;
        jobs.resize(static_cast<size_t>(got) * static_cast<size_t>(k));
        flags.resize(static_cast<size_t>(got));
        int64_t done = 0;              /* the deadline is the sweep's, from now: not the fill's */
        GPAP_TRY(q.launch(jobs.data(), got, k, flags.data(), nullptr,
                          o.seconds > 0.0 ? o.seconds - clock.seconds() : inf, &done));
        append_conflicts(jobs, flags, done, k, out);
        out->stats.probed += done;
        if (done < got) {              /* the deadline stopped the launch inside */
            out->stats.stop = GPAP_PROBE_DEADLINE;
            break;
        }
    }
    return GPAP_OK;
}

/* The shared sweep driver. `next` yields chunks; everything else is budget and bookkeeping. */
template <typename NextChunk>
gpap_status run_sweep(gpap_engine *e, int32_t k, int64_t total, const gpap_probe_options &o,
                      NextChunk next, gpap_probe *out) {
    const Stopwatch clock;
    out->k = k;
    out->stats.total = total;

    if (e->fs->flush_conflict || e->fs->has_empty_clause) {
        /* The formula's own units already conflict, so every set conflicts trivially. */
        out->stats.stop = GPAP_PROBE_UNSAT;
        out->stats.seconds = clock.seconds();
        return GPAP_OK;
    }
    int64_t limit = total;
    if (o.max_tuples > 0 && total > o.max_tuples) {
        /* A WORK BUDGET by default: every conflict found is a genuine entailed clause whatever
         * went unprobed, so only `exhausted` is lost. */
        if (o.refuse_over_max) {
            out->stats.stop = GPAP_PROBE_CEILING;
            out->stats.seconds = clock.seconds();
            return GPAP_OK;
        }
        limit = o.max_tuples;
        out->stats.stop = GPAP_PROBE_CEILING;
    }

    const int32_t batch = gpap::probe_batch(e, k, std::max<int64_t>(limit, 1), o.batch);
    if (batch <= 0) return e->sizing_status;   /* no tuple fits: engine_batch said why */
    {
        /* On the queue when it engages, else in chunks; `options.batch` pins the rows of
         * either. A queued call ends at this block's close, inside the sweep's time. */
        gpap::QueuedCall q(e);
        GPAP_TRY(q.begin(o.batch, limit, k, batch));
        if (q.engaged())
            GPAP_TRY(sweep_on_queue(q, k, limit, o, clock, next, out));
        else
            GPAP_TRY(sweep_in_chunks(e, k, limit, batch, o, clock, next, out));
    }
    out->stats.exhausted =
        (out->stats.stop == GPAP_PROBE_COMPLETE && out->stats.probed == total) ? 1 : 0;
    out->stats.seconds = clock.seconds();
    return GPAP_OK;
}

/* Validate + convert a DIMACS pool, or collect every free literal when the caller passed none. */
gpap_status build_pool(gpap_engine *e, const int32_t *pool, int32_t pool_n,
                       std::vector<int32_t> *out) {
    if (pool == nullptr) {
        int32_t count = 0;
        GPAP_TRY(gpap_free_literals(e, nullptr, &count));
        std::vector<int32_t> lits(static_cast<size_t>(std::max(count, 0)));
        if (count > 0) GPAP_TRY(gpap_free_literals(e, lits.data(), &count));
        out->reserve(lits.size());
        for (int32_t l : lits)
            out->push_back(static_cast<int32_t>(gpap::lit_index_from_dimacs(l, e->fs->num_vars)));
        return GPAP_OK;
    }
    out->reserve(static_cast<size_t>(std::max(pool_n, 0)));
    for (int32_t i = 0; i < pool_n; ++i) {
        const int64_t idx = gpap::lit_index_from_dimacs(pool[i], e->fs->num_vars);
        if (idx < 0) {
            set_error("probe pool: literal %d out of range (formula has %d variables; literals "
                      "are DIMACS, 1..%d or -1..-%d, never 0)",
                      pool[i], e->fs->num_vars, e->fs->num_vars, e->fs->num_vars);
            return GPAP_ERR_ARG;
        }
        out->push_back(static_cast<int32_t>(idx));
    }
    return GPAP_OK;
}

}  // namespace

extern "C" gpap_status gpap_free_literals(gpap_engine *e, int32_t *out, int32_t *count) {
    if (!e || !count) return GPAP_ERR_ARG;
    const int32_t capacity = out ? *count : 0;      /* IN/OUT: what the caller allocated */
    const int32_t n = e->fs->num_vars;
    std::vector<int8_t> assign(static_cast<size_t>(2) * static_cast<size_t>(std::max(n, 0)));
    if (n > 0) GPAP_TRY(gpap_engine_flushed_assignment(e, assign.data()));
    int32_t found = 0;
    for (int32_t v = 0; v < n; ++v) {
        /* Free = the flush settled NEITHER polarity; a settled literal says nothing. */
        if (assign[static_cast<size_t>(2 * v)] || assign[static_cast<size_t>(2 * v + 1)]) continue;
        if (out) {
            /* Bounds-checked BEFORE the write: the point is not to have overrun already. */
            if (found + 2 > capacity) {
                set_error("gpap_free_literals: out holds %d literals, the formula has at least "
                          "%d free (query with out=NULL first)", capacity, found + 2);
                return GPAP_ERR_ARG;
            }
            out[found] = v + 1;
            out[found + 1] = -(v + 1);
        }
        found += 2;
    }
    *count = found;
    return GPAP_OK;
}

extern "C" gpap_status gpap_assume_units(gpap_engine *e, const int32_t *lits, int32_t n) {
    if (!e || (n > 0 && !lits)) return GPAP_ERR_ARG;
    if (n <= 0) return GPAP_OK;
    std::vector<int32_t> row(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) {
        const int64_t idx = gpap::lit_index_from_dimacs(lits[i], e->fs->num_vars);
        if (idx < 0) {
            set_error("gpap_assume_units: literal %d out of range (formula has %d variables)",
                      lits[i], e->fs->num_vars);
            return GPAP_ERR_ARG;
        }
        row[static_cast<size_t>(i)] = static_cast<int32_t>(idx);
    }
    /* reset(1) + apply + recache: propagate the units on top of the current cache and make the
     * result the new baseline — the fixpoint a rebuilt formula's flush would reach. The engine's
     * rows are kept for its next call, those past K too where they may stay. No sizing counted
     * them beside the units' own buffer, so where the two do not fit together (a limit lowered
     * since, many units) the rows go and the units are set once more. */
    const auto set_units = [&](int32_t keep) {
        const gpap_status st = gpap::engine_reset_keeping(e, 1, keep);
        return st != GPAP_OK ? st : gpap_engine_apply(e, row.data(), n);
    };
    gpap_status st = set_units(gpap::rows_may_stay(e) ? std::numeric_limits<int32_t>::max() : e->K);
    if (st == GPAP_ERR_MEMORY) {
        e->refit_next = true;
        st = set_units(1);
    }
    GPAP_TRY(st);
    return gpap_engine_recache_flush(e);
}

extern "C" gpap_status gpap_probe_combinations(gpap_engine *e, const int32_t *pool, int32_t pool_n,
                                               int32_t k, const gpap_probe_options *opts,
                                               gpap_probe **out) {
    if (!e || !out || k < 1) return GPAP_ERR_ARG;
    if (pool && pool_n < 0) return GPAP_ERR_ARG;
    const gpap_probe_options o = opts ? *opts : kDefaults;
    std::vector<int32_t> lits;
    GPAP_TRY(build_pool(e, pool, pool_n, &lits));

    auto *p = new gpap_probe();
    const int64_t total = count_candidates(lits, k, o.same_var == 0, e->fs->num_vars);
    Combinations gen(lits, k, o.same_var == 0);
    const gpap_status rc = run_sweep(
        e, k, total, o,
        [&gen](std::vector<int32_t> &c, int64_t want) { return gen.next_chunk(c, want); }, p);
    if (rc != GPAP_OK) { delete p; return rc; }
    *out = p;
    return GPAP_OK;
}

extern "C" gpap_status gpap_probe_tuples(gpap_engine *e, const int32_t *tuples, int64_t n,
                                         int32_t k, const gpap_probe_options *opts,
                                         gpap_probe **out) {
    if (!e || !out || k < 1 || n < 0 || (n > 0 && !tuples)) return GPAP_ERR_ARG;
    const gpap_probe_options o = opts ? *opts : kDefaults;   /* `same_var` is not read: the rows
                                                             * are exactly the caller's */
    /* Validate the WHOLE matrix before any GPU work: an index past a row's assignment bitmap
     * makes `atomic_or` write into a LATER ROW's words, corrupting a different tuple's answer. */
    for (int64_t i = 0; i < n * k; ++i) {
        if (gpap::lit_index_from_dimacs(tuples[i], e->fs->num_vars) < 0) {
            set_error("probe tuple: literal %d out of range (formula has %d variables; literals "
                      "are DIMACS, 1..%d or -1..-%d, never 0)",
                      tuples[i], e->fs->num_vars, e->fs->num_vars, e->fs->num_vars);
            return GPAP_ERR_ARG;
        }
    }
    auto *p = new gpap_probe();
    int64_t cursor = 0;
    const gpap_status rc = run_sweep(
        e, k, n, o,
        [&](std::vector<int32_t> &c, int64_t want) -> int64_t {
            c.clear();
            const int64_t take = std::min<int64_t>(want, n - cursor);
            for (int64_t i = 0; i < take; ++i)
                for (int32_t j = 0; j < k; ++j)
                    c.push_back(static_cast<int32_t>(
                        gpap::lit_index_from_dimacs(tuples[(cursor + i) * k + j], e->fs->num_vars)));
            cursor += take;
            return take;
        },
        p);
    if (rc != GPAP_OK) { delete p; return rc; }
    *out = p;
    return GPAP_OK;
}

extern "C" int64_t gpap_probe_count(gpap_engine *e, const int32_t *pool, int32_t pool_n,
                                    int32_t k, const gpap_probe_options *opts) {
    if (!e || k < 1) return 0;
    const gpap_probe_options o = opts ? *opts : kDefaults;
    std::vector<int32_t> lits;
    if (build_pool(e, pool, pool_n, &lits) != GPAP_OK) return 0;
    return count_candidates(lits, k, o.same_var == 0, e->fs->num_vars);
}

extern "C" void gpap_probe_free(gpap_probe *p) { delete p; }

extern "C" void gpap_probe_stats_get(const gpap_probe *p, gpap_probe_stats *out) {
    if (!p || !out) return;
    *out = p->stats;
}

extern "C" gpap_status gpap_probe_conflicts(const gpap_probe *p, int32_t *out, int64_t capacity) {
    if (!p || (capacity > 0 && !out)) return GPAP_ERR_ARG;
    const int64_t n = std::min<int64_t>(capacity, p->stats.conflicts);
    if (n > 0)
        std::memcpy(out, p->conflicts.data(),
                    static_cast<size_t>(n) * static_cast<size_t>(p->k) * sizeof(int32_t));
    return GPAP_OK;
}
