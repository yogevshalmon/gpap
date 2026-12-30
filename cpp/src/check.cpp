/* Batched assumption checking: the loops behind both AssumptionChecker faces, so chunking,
 * validate-before-any-launch and padding have one home. Entry point 1 is reset(K) + apply, one
 * launch per K sets (check_in_chunks); a flags-only call runs on the job queue instead when it
 * engages (check_on_queue). This is the packaging around them, over the same public ABI. */
#include "gpap_internal.hpp"

#include <algorithm>
#include <chrono>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

using gpap::lit_index_from_dimacs;
using gpap::set_error;

namespace {

/* Validate the WHOLE input before any launch: an index past a row's bitmap makes atomic_or
 * corrupt a LATER row, and an error after some chunks ran leaves a partial-looking result.
 * Sets *max_len to the longest set, at least 1. */
gpap_status validate_sets(gpap_engine *e, const int32_t *lits, const int64_t *offsets, int64_t n,
                          const int8_t *conflict_out, const int32_t *propagated_out,
                          int64_t *max_len) {
    if (!offsets || !conflict_out || !propagated_out) {
        set_error("gpap_check_sets: %s must not be NULL",
                  !offsets ? "offsets" : !conflict_out ? "conflict_out" : "propagated_out");
        return GPAP_ERR_ARG;
    }
    if (offsets[0] != 0) {
        set_error("gpap_check_sets: offsets[0] must be 0 (got %lld)",
                  static_cast<long long>(offsets[0]));
        return GPAP_ERR_ARG;
    }
    *max_len = 1;
    for (int64_t i = 0; i < n; ++i) {
        const int64_t len = offsets[i + 1] - offsets[i];
        if (len < 0) {
            set_error("gpap_check_sets: offsets must be non-decreasing (set %lld)",
                      static_cast<long long>(i));
            return GPAP_ERR_ARG;
        }
        *max_len = std::max(*max_len, len);
    }
    if (*max_len > std::numeric_limits<int32_t>::max()) {
        set_error("gpap_check_sets: a set with %lld literals exceeds the int32 apply width",
                  static_cast<long long>(*max_len));
        return GPAP_ERR_ARG;
    }
    const int64_t total = offsets[n];
    if (total > 0 && !lits) {
        set_error("gpap_check_sets: lits is NULL but the sets hold %lld literals",
                  static_cast<long long>(total));
        return GPAP_ERR_ARG;
    }
    for (int64_t i = 0; i < total; ++i) {
        if (lit_index_from_dimacs(lits[i], e->fs->num_vars) < 0) {
            set_error("assumption literal %d out of range (formula has %d variables; literals "
                      "are DIMACS, 1..%d or -1..-%d, never 0)",
                      lits[i], e->fs->num_vars, e->fs->num_vars, e->fs->num_vars);
            return GPAP_ERR_ARG;
        }
    }
    return GPAP_OK;
}

/* Sets [a, b) as a (b - a, L) row-major matrix of literal indices with -1 padding: the matrix
 * both paths launch, a chunk's (gpap_engine_apply) and a queued block's (QueuedCall::launch). */
void pad_sets(const gpap_engine *e, const int32_t *lits, const int64_t *offsets, int64_t a,
              int64_t b, int64_t L, std::vector<int32_t> *out) {
    out->assign(static_cast<size_t>(b - a) * static_cast<size_t>(L), -1);
    for (int64_t i = a; i < b; ++i)
        for (int64_t j = offsets[i]; j < offsets[i + 1]; ++j)
            (*out)[static_cast<size_t>(i - a) * static_cast<size_t>(L) +
                   static_cast<size_t>(j - offsets[i])] =
                static_cast<int32_t>(lit_index_from_dimacs(lits[j], e->fs->num_vars));
}

/* FLAGS ONLY, on the queue: a launch takes a block of sets over the call's few rows; a row
 * takes its next set as it finishes one and puts back the words it touched
 * (QueuedCall::launch). That restore is why this path cannot serve assign_out or sat_out,
 * which read a row after its set. A block is padded to its own longest set and cut where its
 * matrix would pass kQueueMaxLits. No deadline: a check runs every set, and where a watchdog
 * stops its launches, each block's are resumed until every set ran. */
gpap_status check_on_queue(gpap_engine *e, gpap::QueuedCall &q, const int32_t *lits,
                           const int64_t *offsets, int64_t n, int8_t *conflict_out,
                           int32_t *propagated_out) {
    std::vector<int32_t> jobs;
    for (int64_t a = 0; a < n;) {
        const int64_t block = q.next_block(std::numeric_limits<double>::infinity());
        int64_t b = a, L = 1;
        while (b < n && b - a < block) {
            const int64_t L2 = std::max(L, offsets[b + 1] - offsets[b]);
            if (b > a && (b - a + 1) * L2 > gpap::kQueueMaxLits) break;
            L = L2;
            ++b;
        }
        pad_sets(e, lits, offsets, a, b, L, &jobs);
        int64_t done = 0;    /* no deadline: a watchdog's slices are resumed inside launch */
        GPAP_TRY(q.launch(jobs.data(), b - a, static_cast<int32_t>(L), conflict_out + a,
                          propagated_out + a, std::numeric_limits<double>::infinity(), &done));
        if (done != b - a) {
            set_error("gpap_check_sets: a queued block of %lld sets returned %lld without a "
                      "deadline", static_cast<long long>(b - a), static_cast<long long>(done));
            return GPAP_ERR_KERNEL;
        }
        a = b;
    }
    return GPAP_OK;
}

/* In chunks of `step` sets: a reset and one launch per chunk, whatever the call reads. */
gpap_status check_in_chunks(gpap_engine *e, const int32_t *lits, const int64_t *offsets,
                            int64_t n, int64_t step, int8_t *conflict_out,
                            int32_t *propagated_out, int8_t *assign_out, int32_t *sat_out) {
    const size_t row_lits = 2 * static_cast<size_t>(e->fs->num_vars);
    std::vector<int32_t> decisions;
    std::vector<int32_t> rows;
    for (int64_t a = 0; a < n; a += step) {
        const int64_t b = std::min(a + step, n);
        const int32_t K = static_cast<int32_t>(b - a);
        /* Pad to the CHUNK's longest set, not the global one: (K, L) is the per-chunk upload. */
        int64_t L = 1;
        for (int64_t i = a; i < b; ++i) L = std::max(L, offsets[i + 1] - offsets[i]);
        pad_sets(e, lits, offsets, a, b, L, &decisions);

        /* The LAST chunk is short: reset to its own size (this is also where GPAP_MODE_AUTO
         * resolves), keeping the first chunk's rows, which the call's sizing counted. */
        GPAP_TRY(gpap::engine_reset_keeping(e, K, static_cast<int32_t>(std::min(step, n))));
        /* The CLEAN kernel restores the packed words its launch touched, so the next reset skips
         * the broadcast, and keeps the bitmap at the fixpoint: flags, counts and the assignment
         * readout (a bitmap readout) are exact after it. Sat counts read the packed words, so a
         * call that wants them takes the plain kernel. Afterwards a packed readout of these rows
         * is refused, never answered from the baseline (engine_reject_if_packed_is_baseline). */
        if (sat_out)
            GPAP_TRY(gpap_engine_apply(e, decisions.data(), static_cast<int32_t>(L)));
        else
            GPAP_TRY(gpap_engine_apply_clean(e, decisions.data(), static_cast<int32_t>(L)));
        GPAP_TRY(gpap_flags(e, nullptr, conflict_out + a, K));
        GPAP_TRY(gpap_num_propagated(e, propagated_out + a, K));
        if (assign_out || sat_out) {
            rows.resize(static_cast<size_t>(K));
            std::iota(rows.begin(), rows.end(), 0);
        }
        if (assign_out) {
            GPAP_TRY(gpap_selection_set(e, 2, rows.data(), K));   /* slot 2: the scratch slot */
            GPAP_TRY(gpap_assignment_rows(e, 2, assign_out + static_cast<size_t>(a) * row_lits,
                                          K));
        }
        if (sat_out)
            GPAP_TRY(gpap_sat_rows(e, rows.data(), K,
                                   sat_out + static_cast<size_t>(a) *
                                                 static_cast<size_t>(e->fs->num_clauses)));
    }
    return GPAP_OK;
}

}  // namespace

extern "C" int64_t gpap_check_chunk_size(gpap_engine *e, int64_t n_sets, int64_t max_lits) {
    if (!e) return 0;
    if (n_sets <= 0) return 1;      /* the documented floor: a launch always holds >= 1 set */
    /* The engine's batch, with the (chunk, L) decision matrix only this entry point allocates. */
    const int32_t k = gpap::engine_batch(
        e, static_cast<int64_t>(sizeof(int32_t)) * std::max<int64_t>(max_lits, 1), 0);
    if (k <= 0) return 0;           /* not even one set fits: engine_batch set the message */
    if (n_sets < k) e->bound = GPAP_BOUND_WORK;
    return std::min<int64_t>(k, n_sets);
}

extern "C" gpap_status gpap_check_sets(gpap_engine *e, const int32_t *lits,
                                       const int64_t *offsets, int64_t n, int32_t chunk,
                                       int8_t *conflict_out, int32_t *propagated_out,
                                       int8_t *assign_out, int32_t *sat_out) {
    /* Every guard names itself: gpap_last_error() is a thread-local nothing clears, so a bare
     * return would leave the caller reading an earlier call's message. */
    if (!e || n < 0) {
        set_error("gpap_check_sets: %s", !e ? "engine must not be NULL" : "n must be >= 0");
        return GPAP_ERR_ARG;
    }
    if (n == 0) return GPAP_OK;
    int64_t max_len = 1;
    GPAP_TRY(validate_sets(e, lits, offsets, n, conflict_out, propagated_out, &max_len));

    /* The sets one chunk takes: the chunk loop's step, and the queue's first block where time
     * matters (queue_blocks.hpp). */
    const int64_t step = chunk > 0 ? chunk : gpap_check_chunk_size(e, n, max_len);
    if (step <= 0) return e->sizing_status;   /* no set fits: gpap_check_chunk_size said why */
    if (chunk > 0) e->bound = GPAP_BOUND_PIN;
    if (!assign_out && !sat_out) {
        /* Flags only: the queue, when it engages (`chunk` > 0 pins its rows). */
        gpap::QueuedCall q(e);
        GPAP_TRY(q.begin(chunk, n, max_len, step));
        if (q.engaged())
            return check_on_queue(e, q, lits, offsets, n, conflict_out, propagated_out);
    }
    return check_in_chunks(e, lits, offsets, n, step, conflict_out, propagated_out, assign_out,
                           sat_out);
}

namespace {

double steady_seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

/* What vivify_on_queue did: the clauses it walked (a prefix of the longest-first order), what
 * that removed, and whether the budget cut the call. */
struct VivifyRun {
    int64_t walked = 0, tests = 0, assumed = 0, removed = 0, shortened = 0;
    bool cut = false;
};

/* gpap_vivify's one path: the clauses in blocks on the queue's rows (QueuedCall::launch_vivify),
 * longest first: a clause's tests run one after another on one row, so a launch ends no sooner
 * than its longest clause, and one that starts last would end last. Sorted, a block pads
 * little; every keep flag goes back to the clause's own literal. The order never changes a
 * flag: the walk on a clause depends on that clause alone. `kwin` is launch_vivify's: > 0 the
 * windowed walk, 0 the plain walk, < 0 the prefix rule; `stamp` its marks' number. With a budget
 * (`call_at` finite) a launch that stops ends the call with the clauses it finished, and so does
 * the budget passing between launches; the clauses after them keep every literal (keep_out was
 * filled with 1). */
gpap_status vivify_on_queue(gpap_engine *e, gpap::QueuedCall &q, const int32_t *lits,
                            const int64_t *offsets, int64_t n, int32_t kwin, int32_t stamp,
                            double call_at, int8_t *keep_out, VivifyRun *run) {
    std::vector<int64_t> order(static_cast<size_t>(n));
    std::iota(order.begin(), order.end(), int64_t{0});
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
        return offsets[a + 1] - offsets[a] > offsets[b + 1] - offsets[b];
    });
    std::vector<int32_t> jobs;
    std::vector<int8_t> keep;
    for (int64_t a = 0; a < n;) {
        const double now = steady_seconds();
        if (a > 0 && now >= call_at) {          /* the budget passed between launches */
            run->cut = true;
            break;
        }
        const int64_t block = q.next_block(call_at - now);
        int64_t b = a, L = 1;
        while (b < n && b - a < block) {
            const int64_t c = order[static_cast<size_t>(b)];
            const int64_t L2 = std::max(L, offsets[c + 1] - offsets[c]);
            if (b > a && (b - a + 1) * L2 > gpap::kQueueMaxLits) break;
            L = L2;
            ++b;
        }
        jobs.assign(static_cast<size_t>(b - a) * static_cast<size_t>(L), -1);
        for (int64_t i = a; i < b; ++i) {
            const int64_t c = order[static_cast<size_t>(i)];
            for (int64_t j = offsets[c]; j < offsets[c + 1]; ++j)
                jobs[static_cast<size_t>(i - a) * static_cast<size_t>(L) +
                     static_cast<size_t>(j - offsets[c])] =
                    static_cast<int32_t>(lit_index_from_dimacs(lits[j], e->fs->num_vars));
        }
        keep.resize(jobs.size());
        /* A launch finishes a prefix of its clauses (`done`): all of them unless the budget
         * stopped it (QueuedCall::run_jobs resumes a watchdog's slices on its own). */
        int64_t done = 0;
        int64_t assumed = 0;
        GPAP_TRY(q.launch_vivify(jobs.data(), b - a, static_cast<int32_t>(L), keep.data(),
                                 &assumed, kwin, stamp, call_at - steady_seconds(), &done));
        run->assumed += assumed;
        if (kwin < 0) run->tests += assumed;    /* the prefix rule assumes a literal a test */
        for (int64_t i = a; i < a + done; ++i) {
            const int64_t c = order[static_cast<size_t>(i)];
            const int64_t len = offsets[c + 1] - offsets[c];
            int64_t gone = 0;
            for (int64_t j = 0; j < len; ++j) {
                const int8_t k = keep[static_cast<size_t>(i - a) * static_cast<size_t>(L) +
                                      static_cast<size_t>(j)];
                keep_out[offsets[c] + j] = k;
                /* The walk tests each literal in turn while the clause holds two. */
                if (kwin >= 0 && len - gone >= 2) run->tests += 1;
                gone += k == 0;
            }
            run->removed += gone;
            run->shortened += gone > 0;
        }
        run->walked += done;
        if (done < b - a) {                     /* the budget stopped the launch */
            run->cut = true;
            break;
        }
        a += done;
    }
    return GPAP_OK;
}

}  // namespace

namespace {

/* gpap_vivify_options::replace, checked before anything runs: every id one of the engine's, named
 * once, and the clause given for it that clause. A replacement is sound because what is left of a
 * clause subsumes it, which says nothing of a clause it was not cut from. */
gpap_status check_named(const gpap_engine *e, const int32_t *lits, const int64_t *offsets,
                        int64_t n, const int64_t *named) {
    std::vector<int64_t> ids;
    for (int64_t i = 0; i < n; ++i)
        if (named[i] != -1) ids.push_back(named[i]);
    std::vector<int32_t> at;
    GPAP_TRY(gpap::formula_find_ids(*e->fs, "gpap_vivify", ids.data(),
                                    static_cast<int64_t>(ids.size()), &at));
    size_t k = 0;
    for (int64_t i = 0; i < n; ++i)
        if (named[i] != -1 && !e->fs->clauses->is(at[k++], lits + offsets[i],
                                                  offsets[i + 1] - offsets[i], e->fs->num_vars)) {
            set_error("gpap_vivify: clause %lld of the call is not the clause with the id %lld: "
                      "`replace` takes the literals of the clause it names, each once",
                      static_cast<long long>(i), static_cast<long long>(named[i]));
            return GPAP_ERR_ARG;
        }
    return GPAP_OK;
}

/* Put a finished call's results back: one update with what is left of every named clause that lost
 * a literal, in the call's order. None: no update, and the rows stay. */
gpap_status put_back(gpap_engine *e, const int32_t *lits, const int64_t *offsets, int64_t n,
                     const int64_t *named, const int8_t *keep) {
    std::vector<int64_t> remove;
    std::vector<int32_t> flat, lens;
    for (int64_t i = 0; i < n; ++i) {
        const int64_t a = offsets[i], b = offsets[i + 1];
        if (named[i] == -1 || std::find(keep + a, keep + b, int8_t{0}) == keep + b) continue;
        const size_t before = flat.size();
        for (int64_t j = a; j < b; ++j)
            if (keep[j]) flat.push_back(lits[j]);
        remove.push_back(named[i]);
        lens.push_back(static_cast<int32_t>(flat.size() - before));
    }
    return gpap::engine_replace_clauses(e, "gpap_vivify", remove.data(), flat.data(), lens.data(),
                                        static_cast<int32_t>(remove.size()));   /* distinct ids */
}

/* gpap_vivify's call on the queue, its arguments checked. The queue's rows are free again when it
 * returns, so that an update may follow. */
gpap_status run_vivify(gpap_engine *e, const int32_t *lits, const int64_t *offsets, int64_t n,
                       int64_t width, const gpap_vivify_options &o, double t0, int8_t *keep_out,
                       VivifyRun *run) {
    /* launch_vivify's window: the prefix rule (< 0), the plain walk (0: a window of 1, or one that
     * holds every clause and leaves nothing to share), or the windowed walk, two rows a clause,
     * its work and base rows. */
    const int32_t window = o.window ? o.window : 8;
    const int32_t kwin = o.prefix ? -1 : window >= 2 && width > window ? window : 0;
    /* The keep flags of one launch have the shape of its job matrix: at most kQueueMaxLits,
     * or one clause alone. Counted by begin, beside the matrix (queue_call_bytes), as are the
     * marks a first marking call takes. The rows a clause takes at most (`requested`), and a job
     * a clause (`n_sets`): the matrix has a row a clause, so counting a job a literal over-counts
     * it by the clauses' length, and with no chunk loop to fall back on (`chunked` false: begin
     * engages however few the clauses), an over-count is a refusal. */
    const int64_t keep_bytes =
        std::min<int64_t>(n * width, std::max<int64_t>(gpap::kQueueMaxLits, width));
    const int64_t mark_bytes = o.mark > 0 ? gpap::formula_marks_bytes(*e->fs) : 0;
    const int64_t rows = std::min<int64_t>(n * (kwin > 0 ? 2 : 1),
                                           std::numeric_limits<int32_t>::max() - 1);
    gpap::QueuedCall q(e);
    GPAP_TRY(q.begin(static_cast<int32_t>(rows), n, width, 4096, 0, false,
                     keep_bytes + mark_bytes, /*chunked=*/false));
    if (!q.engaged()) {
        std::string why;
        if (const gpap_status st = q.memory_refusal(&why); st != GPAP_OK) {
            set_error("%s", why.c_str());
            return st;
        }
        set_error("gpap_vivify: the queue did not engage: %s", q.declined().c_str());
        return GPAP_ERR_KERNEL;
    }
    if (!q.can_vivify()) {
        set_error("kernel 'vivify' is not part of the %s backend", e->gpu->backend());
        return GPAP_ERR_KERNEL;
    }
    if (o.mark > 0) GPAP_TRY(gpap::formula_marks_ready(*e->fs));
    const double call_at = o.seconds > 0.0 ? t0 + o.seconds
                                           : std::numeric_limits<double>::infinity();
    return vivify_on_queue(e, q, lits, offsets, n, kwin, o.mark, call_at, keep_out, run);
}

}  // namespace

/* Batched vivification: validate everything first, as gpap_check_sets does, then run on the
 * queue, the one path (run_vivify), then put the results back where the caller asked. */
extern "C" gpap_status gpap_vivify(gpap_engine *e, const int32_t *lits, const int64_t *offsets,
                                   int64_t n, const gpap_vivify_options *opts, int8_t *keep_out,
                                   gpap_vivify_stats *stats_out) {
    const double t0 = steady_seconds();
    gpap_vivify_options o{};                    /* {0} and NULL are the same call */
    if (opts) o = *opts;
    if (stats_out) *stats_out = gpap_vivify_stats{};
    if (!e || n < 0) {
        set_error("gpap_vivify: %s", !e ? "engine must not be NULL" : "n must be >= 0");
        return GPAP_ERR_ARG;
    }
    if (!(o.seconds >= 0.0) || o.window < 0 || (o.prefix != 0 && o.prefix != 1)) {
        set_error("gpap_vivify: %s", !(o.seconds >= 0.0) ? "seconds must be >= 0"
                                     : o.window < 0    ? "window must be >= 0"
                                                       : "prefix must be 0 or 1");
        return GPAP_ERR_ARG;
    }
    if (o.mark < 0 || o.mark == GPAP_MARK_NONE) {
        set_error("gpap_vivify: mark must be 0 (no marks) or a number from 1 to %d, got %d",
                  GPAP_MARK_NONE - 1, o.mark);
        return GPAP_ERR_ARG;
    }
    if (stats_out) stats_out->clauses = n;
    if (n == 0) return GPAP_OK;
    if (!offsets || !keep_out) {
        set_error("gpap_vivify: %s must not be NULL", !offsets ? "offsets" : "keep_out");
        return GPAP_ERR_ARG;
    }
    if (offsets[0] != 0) {
        set_error("gpap_vivify: offsets[0] must be 0 (got %lld)", static_cast<long long>(offsets[0]));
        return GPAP_ERR_ARG;
    }
    int64_t width = 1;
    for (int64_t i = 0; i < n; ++i) {
        const int64_t len = offsets[i + 1] - offsets[i];
        if (len < 0) {
            set_error("gpap_vivify: offsets must be non-decreasing (clause %lld)",
                      static_cast<long long>(i));
            return GPAP_ERR_ARG;
        }
        width = std::max(width, len);
    }
    if (width > std::numeric_limits<int32_t>::max()) {
        set_error("gpap_vivify: a clause of %lld literals exceeds the int32 job width",
                  static_cast<long long>(width));
        return GPAP_ERR_ARG;
    }
    const int64_t total = offsets[n];
    if (total > 0 && !lits) {
        set_error("gpap_vivify: lits is NULL but the clauses hold %lld literals",
                  static_cast<long long>(total));
        return GPAP_ERR_ARG;
    }
    for (int64_t i = 0; i < total; ++i)
        if (lit_index_from_dimacs(lits[i], e->fs->num_vars) < 0) {
            set_error("gpap_vivify: literal %d out of range (formula has %d variables)", lits[i],
                      e->fs->num_vars);
            return GPAP_ERR_ARG;
        }
    if (o.replace) GPAP_TRY(check_named(e, lits, offsets, n, o.replace));
    std::fill(keep_out, keep_out + total, static_cast<int8_t>(1));

    VivifyRun run;
    GPAP_TRY(run_vivify(e, lits, offsets, n, width, o, t0, keep_out, &run));
    const gpap_status st = o.replace ? put_back(e, lits, offsets, n, o.replace, keep_out)
                                     : GPAP_OK;
    if (stats_out) {              /* the results stand where putting them back failed */
        stats_out->walked = run.walked;
        stats_out->tests = run.tests;
        stats_out->assumed = run.assumed;
        stats_out->removed = run.removed;
        stats_out->shortened = run.shortened;
        stats_out->stop = run.cut ? GPAP_PROBE_DEADLINE : GPAP_PROBE_COMPLETE;
        stats_out->seconds = steady_seconds() - t0;
    }
    return st;
}
