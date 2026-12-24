/* The width-1 failed-literal fixpoint (gpap_probe_fixpoint, gpap.h): probe every free literal,
 * fold the negation of each failed one into the baseline, until every free literal has been
 * probed from the final root without a conflict.
 *
 * The schedule is on the host and decides only how soon the fixpoint is reached, never what it
 * is: every failed literal fails from a root the formula entails (sound), and the call reports
 * the fixpoint only when every literal free at the final root has been probed from that root
 * without a conflict (complete). Two things make it cheap:
 *  - a VERSION per root: a fold moves the root, and a literal is probed again only if it has not
 *    been shown at the current one;
 *  - the CHASE: after a fold, the literals it can have made fail are probed first: ring 0, the
 *    negations of the free literals of every long clause that lost a literal; once ring 0 finds
 *    nothing, a walk back from it along binary implications, a block at a time, until kChaseIdle
 *    chase blocks in a row (ring 0's count) find nothing.
 * Block sizes are fixed counts, never the rows, the batch, the memory or a time, and folds
 * happen only between blocks, so which literals fail, and in which order, is a function of the
 * formula alone, unless a budget cuts the call. The measurements behind each choice are the
 * fixpoint's findings.
 *
 * Two ways to run a block's launches and the folds, each its own class behind one driver: on
 * the queue, folding in place (QueuedCall::fold), and in chunks, folding with
 * gpap_assume_units. A block runs in as many launches as the executor gives it (on the queue,
 * whole blocks, which stop themselves at a deadline where the device has a clock, and
 * otherwise whole blocks unless a watchdog bounds the call or a deadline is near), none of
 * them folding, so the launches never change what fails.
 *
 * On the queue a probe costs less than a queued job where the plug has the probe kernel
 * (bcp.py, _bcp_probe_kernel): a literal that was true in a state which did not conflict is
 * MARKED and not probed again at that root, and in a pass a row may KEEP ITS STATE from one
 * probe to the next. Both leave every verdict exact, so they change the time a block takes and
 * nothing the schedule sees: the failed list stays a function of the formula. */
#include "gpap_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

using gpap::dimacs_from_lit_index;
using gpap::set_error;

namespace {

/* The schedule's counts, each chosen by time over several values on formulas with long and
 * short chains (the fixpoint's findings). A pass's first block, and its next block after a
 * fold; later blocks grow eightfold up to the queue's cap. Smaller folds sooner and launches
 * more; larger probes more from a weaker root. */
constexpr int64_t kPassFirst = 32768;
/* A chase block: ring 0, or the walk back from it. About one literal per row of a GPU's queue:
 * a launch of one job a row takes about as long as its deepest probe, so a chase block costs
 * about one probe's time, the chase's unit of progress. */
constexpr int64_t kChaseBlock = 2048;
/* Chase blocks in a row without a failure before the chase gives up and the pass resumes: a
 * longer chase probes deeper literals for nothing. */
constexpr int32_t kChaseIdle = 2;
/* A pass launch keeps states (QueuedCall::launch_probes) only where it pays, which the call
 * measures, free to use the rows and what the launches report since no verdict depends on it:
 *  - a launch is eligible where a row takes at least kKeepJobsPerRow of its probes: a row's
 *    budget doubles from one (bcp.py, _bcp_probe_kernel), so only after about that many does
 *    a state take sixteen, and a test with fewer measures states that never grew;
 *  - the first eligible launch, and every kKeepTestEvery-th after it, is a test: a quarter of
 *    the rows start every probe from the baseline and the rest keep states, on the one queue,
 *    so both see the same literals. States are kept in the launches that follow if a probe on
 *    a kept state walked under nine tenths of what a probe from the baseline did (a probe that
 *    clashes with a state runs twice, and that is counted). The quarter is the control: where
 *    states pay they pay several times over, and where they do not they cost a fraction, so
 *    the test itself leans their way;
 *  - a test where one side ran no probe cannot compare, and keeps them. A GPU runs every row
 *    at once, so both sides take jobs; a device that runs a group's rows one after another
 *    (PoCL on a CPU) gives every job to the first rows, the control, and without this would
 *    never keep a state. Under four rows there is no control: states are kept.
 * A chase block never keeps states: its literals are the ones likely to fail. */
constexpr int64_t kKeepJobsPerRow = 32;
constexpr int64_t kKeepTestEvery = 4;

class Clock {
  public:
    double seconds() const {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
    }

  private:
    std::chrono::steady_clock::time_point t0_ = std::chrono::steady_clock::now();
};

/* The literals a fold can have made fail, from the formula's lists on the host (its occurrence
 * lists: occ[l] holds the clauses with ~l, binaries first with the other literal as payload). A
 * literal x can fail from the new root and not from the old one only if its propagation reaches
 * a clause the fold changed, so the first candidates are the negations of the free literals of
 * every long clause that lost a literal (ring 0), and then the literals implying one of those
 * through a binary clause, one hop per ring. The clause table (long clause -> literals) is the
 * inverse of the long occurrence lists, built at the first fold of a call: the device has none,
 * by design. */
class Neighbourhood {
  public:
    explicit Neighbourhood(int32_t num_vars)
        : seen_(static_cast<size_t>(2) * static_cast<size_t>(num_vars), 0) {}

    /* The formula's occurrence lists, which everything below walks: due before the first ring 0,
     * and not before, since a call that folds nothing needs none and they may have to be read
     * back from the device. They must stay until the last walk. */
    void use(const gpap_formula *lists) { f_ = lists; }
    bool has_lists() const { return f_ != nullptr; }

    /* A new walk: nothing in it has been seen or expanded. */
    void start() {
        if (++stamp_ == std::numeric_limits<int32_t>::max()) {
            std::fill(seen_.begin(), seen_.end(), 0);
            stamp_ = 1;
        }
        expanded_ = 0;
    }

    /* Append the members of `more` the walk has not seen. */
    void append(const std::vector<int32_t> &more, std::vector<int32_t> &walk) {
        for (int32_t l : more) {
            int32_t &s = seen_[static_cast<size_t>(l)];
            if (s == stamp_) continue;
            s = stamp_;
            walk.push_back(l);
        }
    }

    /* Ring 0 of a fold that set `fixed` true, ascending, and marked seen. Not filtered by what
     * the chase saw before: the root moved, so those literals are pending again. Call it right
     * after start(): a literal already seen in this walk is left out. Each clause is read once
     * per fold however many of its literals the fold set false, so a fold costs at most the
     * long clauses' size; reading a clause once per lost literal is quadratic in the clause
     * length (FIXPOINT_FINDINGS.md §6). */
    void ring0(const std::vector<int32_t> &fixed, const std::vector<uint8_t> &free_var,
               std::vector<int32_t> &out) {
        build_table();
        if (++cl_stamp_ == std::numeric_limits<int32_t>::max()) {
            std::fill(cl_seen_.begin(), cl_seen_.end(), 0);
            cl_stamp_ = 1;
        }
        out.clear();
        for (int32_t t : fixed) {
            const int32_t lo = f_->occ_mid[static_cast<size_t>(t)];
            const int32_t hi = f_->occ_offsets[static_cast<size_t>(t) + 1];
            for (int32_t o = lo; o < hi; ++o) {        /* the long clauses holding ~t */
                const int32_t c = f_->occ_clauses[static_cast<size_t>(o)];
                int32_t &cs = cl_seen_[static_cast<size_t>(c)];
                if (cs == cl_stamp_) continue;
                cs = cl_stamp_;
                for (int64_t j = cl_off_[static_cast<size_t>(c)];
                     j < cl_off_[static_cast<size_t>(c) + 1]; ++j) {
                    const int32_t y = cl_lits_[static_cast<size_t>(j)];
                    if (!free_var[static_cast<size_t>(y >> 1)]) continue;
                    int32_t &s = seen_[static_cast<size_t>(y ^ 1)];
                    if (s == stamp_) continue;
                    s = stamp_;
                    out.push_back(y ^ 1);
                }
            }
        }
        std::sort(out.begin(), out.end());
    }

    /* Walk one member further back, breadth first: append the free literals, not yet seen,
     * that imply the next unexpanded member through a binary clause. A binary clause (x | q)
     * sits in occ[~x] with payload q, and gives ~q => x. False when every member is expanded. */
    bool extend(std::vector<int32_t> &walk, const std::vector<uint8_t> &free_var) {
        if (expanded_ >= walk.size()) return false;
        const size_t nx = static_cast<size_t>(walk[expanded_++] ^ 1);
        for (int32_t o = f_->occ_offsets[nx]; o < f_->occ_mid[nx]; ++o) {
            const int32_t l = (f_->occ_clauses[static_cast<size_t>(o)] & ~GPAP_OCC_BIN_TAG) ^ 1;
            if (!free_var[static_cast<size_t>(l >> 1)]) continue;
            int32_t &s = seen_[static_cast<size_t>(l)];
            if (s == stamp_) continue;
            s = stamp_;
            walk.push_back(l);
        }
        return true;
    }

  private:

    void build_table() {
        if (built_) return;
        built_ = true;
        const size_t n_long = static_cast<size_t>(std::max(f_->num_long, 0));
        const size_t n_lit = static_cast<size_t>(2) * static_cast<size_t>(f_->num_vars);
        cl_seen_.assign(n_long, 0);
        cl_off_.assign(n_long + 1, 0);
        for (size_t l = 0; l < n_lit; ++l)
            for (int32_t o = f_->occ_mid[l]; o < f_->occ_offsets[l + 1]; ++o)
                cl_off_[static_cast<size_t>(f_->occ_clauses[static_cast<size_t>(o)]) + 1] += 1;
        for (size_t c = 0; c < n_long; ++c) cl_off_[c + 1] += cl_off_[c];
        cl_lits_.assign(static_cast<size_t>(cl_off_[n_long]), 0);
        std::vector<int64_t> at(cl_off_.begin(), cl_off_.end() - 1);
        for (size_t l = 0; l < n_lit; ++l)
            for (int32_t o = f_->occ_mid[l]; o < f_->occ_offsets[l + 1]; ++o) {
                const size_t c = static_cast<size_t>(f_->occ_clauses[static_cast<size_t>(o)]);
                cl_lits_[static_cast<size_t>(at[c]++)] = static_cast<int32_t>(l) ^ 1;  /* ~l is in c */
            }
    }

    const gpap_formula *f_ = nullptr;
    bool built_ = false;
    std::vector<int64_t> cl_off_;
    std::vector<int32_t> cl_lits_;
    std::vector<int32_t> cl_seen_;    /* per long clause: the ring-0 call that last read it */
    int32_t cl_stamp_ = 0;
    std::vector<int32_t> seen_;
    int32_t stamp_ = 0;
    size_t expanded_ = 0;             /* walk members whose back neighbours are appended */
};

/* Which literal to probe next: the chase of the last fold first, then the pass. Pure host. */
class Schedule {
  public:
    Schedule(int32_t num_vars, const std::vector<int8_t> &assignment)
        : n_lit_(2 * num_vars), first_(kPassFirst), block_(first_),
          shown_(static_cast<size_t>(n_lit_), -1),
          free_var_(static_cast<size_t>(num_vars), 0), near_(num_vars) {
        for (int32_t v = 0; v < num_vars; ++v)
            free_var_[static_cast<size_t>(v)] =
                !(assignment[static_cast<size_t>(2 * v)] || assignment[static_cast<size_t>(2 * v + 1)]);
    }

    /* The next block; false when nothing is pending: the fixpoint. Nothing here reads a
     * budget: a deadline may split a block into launches and a budget may cut one short
     * (drive), never move a fold. Counted only once recorded, so a block the budget leaves
     * unrun counts nowhere. A chase block takes ring 0 alone first; once ring 0 is spent
     * without a failure, the walk back along binary implications. A literal further back
     * implies more, so its probe is deeper: mixing them into ring 0's blocks is slower where
     * ring 0 finds the chain (measured: the fixpoint's findings). */
    bool next(std::vector<int32_t> &jobs) {
        jobs.clear();
        while (jobs.empty()) {
            if (chasing_) {
                const int64_t want = kChaseBlock;
                const bool in_ring0 = head_ < ring0_end_;
                while (static_cast<int64_t>(jobs.size()) < want) {
                    if (head_ < walk_.size() && (!in_ring0 || head_ < ring0_end_)) {
                        const int32_t l = walk_[head_++];
                        if (pending(l)) jobs.push_back(l);
                    } else if (in_ring0 || !near_.extend(walk_, free_var_)) {
                        break;                         /* ring 0's end, or the walk is spent */
                    }
                }
                if (!jobs.empty()) {
                    last_chased_ = true;
                    return true;
                }
                if (!in_ring0) chasing_ = false;       /* the walk is spent: back to the pass */
                continue;                              /* ring 0 held nothing pending: walk on */
            }
            last_chased_ = false;
            const int64_t want = block_;
            while (cursor_ < n_lit_ && static_cast<int64_t>(jobs.size()) < want) {
                if (pending(cursor_)) jobs.push_back(cursor_);
                ++cursor_;
            }
            if (!jobs.empty()) {
                if (!pass_launched_) {
                    pass_launched_ = true;
                    new_pass_ = true;
                }
                block_ = std::min<int64_t>(block_ * 8, gpap::kQueueMaxJobs);
                return true;
            }
            if (!pass_launched_) return false;         /* a whole pass with nothing pending */
            cursor_ = 0;                               /* a fold left literals to show again */
            pass_launched_ = false;
        }
        return true;
    }

    /* A block's flags for `jobs` (the whole block, or the part a deadline let run): the failed
     * ones go to `failed`, the rest are shown. A chase block that found nothing counts against
     * the chase, which stops after kChaseIdle. */
    void record(const std::vector<int32_t> &jobs, const int8_t *flags,
                std::vector<int32_t> &failed) {
        failed.clear();
        if (last_chased_) chased_ += static_cast<int64_t>(jobs.size());
        passes_ += new_pass_ ? 1 : 0;
        new_pass_ = false;
        for (size_t i = 0; i < jobs.size(); ++i) {
            if (flags[i]) failed.push_back(jobs[i]);
            else shown_[static_cast<size_t>(jobs[i])] = version_;
        }
        if (last_chased_ && failed.empty() && ++idle_ >= kChaseIdle) chasing_ = false;
    }

    /* The lists the chase walks: due before the first `folded` (Neighbourhood::use). */
    Neighbourhood &near() { return near_; }

    /* A fold set `fixed` true: the root moved. A new walk starts at the fold's ring 0, and the
     * part of the last walk not yet probed follows it: the root only grew, so it still counts. */
    void folded(const std::vector<int32_t> &fixed) {
        ++version_;
        ++folds_;
        for (int32_t t : fixed) free_var_[static_cast<size_t>(t >> 1)] = 0;
        block_ = first_;
        std::vector<int32_t> rest;
        if (chasing_) rest.assign(walk_.begin() + static_cast<std::ptrdiff_t>(head_), walk_.end());
        near_.start();
        near_.ring0(fixed, free_var_, walk_);
        ring0_end_ = walk_.size();
        near_.append(rest, walk_);
        head_ = 0;
        idle_ = 0;
        chasing_ = true;
    }

    /* A fold after which no block runs: it counts, and nothing is scheduled from it. */
    void counted_fold() { ++folds_; }

    /* The block next() gave last is a chase block, not a pass block. */
    bool chased_last() const { return last_chased_; }
    int64_t passes() const { return passes_; }
    int64_t folds() const { return folds_; }
    int64_t chased() const { return chased_; }

  private:
    bool pending(int32_t l) const {
        return free_var_[static_cast<size_t>(l >> 1)] && shown_[static_cast<size_t>(l)] != version_;
    }

    const int32_t n_lit_;
    const int64_t first_;
    int64_t block_;
    int32_t version_ = 0;
    std::vector<int32_t> shown_;      /* per literal: the root version it was last shown at */
    std::vector<uint8_t> free_var_;
    int32_t cursor_ = 0;
    bool pass_launched_ = false;
    bool new_pass_ = false;           /* the next recorded block opens a pass */
    int64_t passes_ = 0, folds_ = 0, chased_ = 0;
    Neighbourhood near_;
    bool chasing_ = false, last_chased_ = false;
    std::vector<int32_t> walk_;       /* the chase's literals, in walk order */
    size_t head_ = 0;                 /* the next one to probe */
    size_t ring0_end_ = 0;            /* walk_[0, ring0_end_) is the fold's ring 0 */
    int32_t idle_ = 0;                /* chase blocks in a row that found nothing */
};

/* Launches and folds on the queue's rows, folding in place (QueuedCall::fold). The probe kernel
 * where the call has marks, else a queued job a literal. */
class QueueRows {
  public:
    QueueRows(gpap::QueuedCall &q, int64_t rows) : q_(q), rows_(rows) {}
    /* The sets of a block's next launch, `left` of it still to run. Where the call's launches
     * stop themselves, the whole block (the block rule's cap). Otherwise a watchdog splits a
     * block by the clock's rule of queue_blocks.hpp with no budget: a deadline sizes no launch
     * here (only a near one does, in drive). A split launch takes at least the chunk, which
     * that rule's first launch takes too, so a small chase block before it does not restart
     * the growth from a few sets. */
    int64_t launch_size(int64_t left) const {
        const int64_t rule = q_.next_block(std::numeric_limits<double>::infinity());
        return std::min(left, std::max(rule, q_.work().first));
    }
    int64_t rows() const { return rows_; }
    /* Whether a launch stops itself at the deadline it is given (QueuedCall::can_stop). */
    bool stops() const { return q_.can_stop(); }
    /* `n` probes, `seconds_left` of the call's deadline: `*done` of them finished, a prefix,
     * all `n` unless the deadline stopped the launch; flags past them are not written. */
    gpap_status launch(const int32_t *jobs, int64_t n, bool keep_states, int8_t *flags,
                       int64_t *marked, double seconds_left, int64_t *done) {
        if (!q_.can_mark()) return q_.launch(jobs, n, 1, flags, nullptr, seconds_left, done);
        const int32_t rows = static_cast<int32_t>(rows_);
        const bool test = keep_states && eligible_++ % kKeepTestEvery == 0;
        const int32_t keep_from = !keep_states ? rows : test ? rows / 4 : keep_wins_ ? 0 : rows;
        gpap::QueuedCall::ProbeWork w;
        GPAP_TRY(q_.launch_probes(jobs, n, keep_from, flags, seconds_left, done, &w));
        if (test)                                  /* ops a probe: kept under 0.9 of plain */
            keep_wins_ = w.run[0] == 0 || w.run[1] == 0 ||
                         10.0 * static_cast<double>(w.ops[1]) * static_cast<double>(w.run[0]) <
                         9.0 * static_cast<double>(w.ops[0]) * static_cast<double>(w.run[1]);
        for (int64_t i = 0; i < *done; ++i) {      /* a mark's verdict is "does not fail" */
            if (flags[i] != 2) continue;
            flags[i] = 0;
            *marked += 1;
        }
        return GPAP_OK;
    }
    gpap_status fold(const std::vector<int32_t> &units, std::vector<int32_t> &fixed,
                     bool *conflict) {
        return q_.fold(units.data(), static_cast<int32_t>(units.size()), &fixed, conflict);
    }

  private:
    gpap::QueuedCall &q_;
    int64_t rows_;
    int64_t eligible_ = 0;           /* launches so far that could keep states */
    bool keep_wins_ = false;         /* the last test: a probe on a kept state walked less */
};

/* Launches and folds in chunks: a reset and a CLEAN launch per chunk of a block, and
 * gpap_assume_units per fold. Where the queue declines, or its plug has no rebase kernel. */
class ChunkRows {
  public:
    ChunkRows(gpap_engine *e, int32_t batch) : e_(e), batch_(std::max(batch, 1)) {}
    /* A chunk per launch. */
    int64_t launch_size(int64_t left) const { return std::min<int64_t>(left, batch_); }
    int64_t rows() const { return batch_; }
    /* A chunk runs to its end: the deadline is checked between chunks. */
    bool stops() const { return false; }
    gpap_status launch(const int32_t *jobs, int64_t n, bool, int8_t *flags, int64_t *, double,
                       int64_t *done) {
        GPAP_TRY(gpap::engine_reset_keeping(e_, static_cast<int32_t>(n), batch_));
        GPAP_TRY(gpap_engine_apply_clean(e_, jobs, 1));
        *done = n;
        return gpap_flags(e_, nullptr, flags, static_cast<int32_t>(n));
    }
    gpap_status fold(const std::vector<int32_t> &units, std::vector<int32_t> &fixed,
                     bool *conflict) {
        const size_t n_lit = static_cast<size_t>(2) * static_cast<size_t>(e_->fs->num_vars);
        before_.resize(n_lit);
        after_.resize(n_lit);
        GPAP_TRY(gpap_engine_flushed_assignment(e_, before_.data()));
        lits_.resize(units.size());
        for (size_t i = 0; i < units.size(); ++i) lits_[i] = dimacs_from_lit_index(units[i]);
        GPAP_TRY(gpap_assume_units(e_, lits_.data(), static_cast<int32_t>(lits_.size())));
        *conflict = e_->fs->flush_conflict != 0;
        fixed.clear();
        if (*conflict) return GPAP_OK;
        GPAP_TRY(gpap_engine_flushed_assignment(e_, after_.data()));
        for (size_t l = 0; l < n_lit; ++l)
            if (after_[l] && !before_[l]) fixed.push_back(static_cast<int32_t>(l));
        return GPAP_OK;
    }

  private:
    gpap_engine *e_;
    int32_t batch_;
    std::vector<int8_t> before_, after_;
    std::vector<int32_t> lits_;
};

/* The one driver: next block, its launches, record, fold what failed. A block runs in as
 * many launches as the executor gives it, with no fold between them, so the blocks, and with
 * them which literals fail, do not depend on the rows, the launches or the clock, unless a
 * budget cuts the call.
 *
 * The budget cuts a block, never reshapes one: `max_tuples` ends a block at the probe it
 * allows, and a deadline stops the block's launch where it falls, where launches stop
 * themselves (Rows::stops); elsewhere a block whose time at the last block's pace would not fit
 * before the deadline runs in launches no larger than the last one (nor smaller than a first
 * pass block), the deadline checked between them. The part of a cut block that ran, a prefix,
 * is recorded and folded like a whole block, so the baseline holds every literal reported
 * failed, and the call stops.
 * The schedule is asked before the budget, so a call whose last block ran in full is
 * complete, whatever its budget. */
template <typename Rows>
gpap_status drive(gpap_engine *e, Rows &rows, Schedule &s, const gpap_probe_options &o,
                  const Clock &clock, gpap_probe *out) {
    std::unique_ptr<gpap_formula> read;                /* the lists, where the device has them */
    std::vector<int32_t> jobs, failed, fixed, units;
    std::vector<int8_t> flags;
    int64_t left = o.max_tuples > 0 ? o.max_tuples : std::numeric_limits<int64_t>::max();
    double took = 0.0;     /* the last block's seconds, its literals, and the last launch's */
    int64_t ran = 0, step = 0;
    out->stats.stop = GPAP_PROBE_COMPLETE;
    for (;;) {
        if (!s.next(jobs)) break;                      /* the fixpoint */
        /* Checked BETWEEN launches: abandoning one mid-flight leaves rows half-written. */
        const double now = clock.seconds();
        if (o.seconds > 0.0 && now > o.seconds) {
            out->stats.stop = GPAP_PROBE_DEADLINE;
            break;
        }
        if (left == 0) {
            out->stats.stop = GPAP_PROBE_CEILING;
            break;
        }
        const int64_t n = static_cast<int64_t>(jobs.size());
        const int64_t end = std::min(n, left);         /* the probes the budget allows */
        const double left_s = o.seconds - now;
        const bool tight = !rows.stops() && o.seconds > 0.0 && ran > 0 && step > 0 &&
                           took * static_cast<double>(end) >= left_s * static_cast<double>(ran);
        const double t0 = clock.seconds();
        flags.resize(jobs.size());
        int64_t a = 0;
        while (a < end) {
            if (a > 0 && o.seconds > 0.0 && clock.seconds() > o.seconds) break;
            const int64_t m = std::min(rows.launch_size(end - a),
                                       tight ? std::max(step, kPassFirst) : end - a);
            const bool keep = !s.chased_last() && m >= kKeepJobsPerRow * rows.rows();
            const double seconds_left = o.seconds > 0.0
                                            ? o.seconds - clock.seconds()
                                            : std::numeric_limits<double>::infinity();
            int64_t done = 0;
            GPAP_TRY(rows.launch(jobs.data() + a, m, keep, flags.data() + a,
                                 &out->fixpoint.marked, seconds_left, &done));
            out->fixpoint.launches += 1;
            step = m;
            a += done;
            if (done < m) break;                       /* the deadline stopped the launch */
        }
        const bool cut = a < n;
        jobs.resize(static_cast<size_t>(a));
        took = clock.seconds() - t0;
        ran = a;
        out->stats.probed += a;
        left -= a;
        s.record(jobs, flags.data(), failed);
        if (cut) out->stats.stop = a < end ? GPAP_PROBE_DEADLINE : GPAP_PROBE_CEILING;
        if (failed.empty()) {
            if (cut) break;
            continue;
        }
        units.resize(failed.size());
        for (size_t i = 0; i < failed.size(); ++i) {
            units[i] = failed[i] ^ 1;                  /* l failed, so ~l holds */
            out->conflicts.push_back(dimacs_from_lit_index(failed[i]));
        }
        out->stats.conflicts += static_cast<int64_t>(failed.size());
        bool conflict = false;
        GPAP_TRY(rows.fold(units, fixed, &conflict));
        if (conflict) {
            out->stats.stop = GPAP_PROBE_UNSAT;        /* the folded units conflict: unsat */
            break;
        }
        if (cut) {                                     /* no block follows: no chase to set up */
            s.counted_fold();
            break;
        }
        if (!s.near().has_lists()) {
            const gpap_formula *lists = nullptr;
            GPAP_TRY(gpap::formula_host_lists(*e->fs, &read, &lists));
            s.near().use(lists);
        }
        s.folded(fixed);
    }
    return GPAP_OK;
}

/* The call; the entry point below guards it. */
gpap_status fixpoint_call(gpap_engine *e, const gpap_probe_options *opts, gpap_probe **out) {
    const gpap_probe_options o = opts ? *opts : gpap_probe_options{};
    const Clock clock;
    auto p = std::make_unique<gpap_probe>();
    p->k = 1;
    auto finish = [&]() {
        p->stats.total = p->stats.probed;
        p->stats.exhausted = p->stats.stop == GPAP_PROBE_COMPLETE ? 1 : 0;
        p->stats.seconds = clock.seconds();
        *out = p.release();
        return GPAP_OK;
    };
    if (e->fs->flush_conflict || e->fs->has_empty_clause) {
        /* The formula's own units already conflict: every literal fails trivially. */
        p->stats.stop = GPAP_PROBE_UNSAT;
        return finish();
    }
    const size_t n_lit = static_cast<size_t>(2) * static_cast<size_t>(e->fs->num_vars);
    std::vector<int8_t> assignment(n_lit, 0);
    if (n_lit) GPAP_TRY(gpap_engine_flushed_assignment(e, assignment.data()));
    int64_t n_free = 0;
    for (size_t l = 0; l < n_lit; ++l) n_free += !assignment[l] && !assignment[l ^ 1];
    if (n_free == 0) {
        p->stats.stop = GPAP_PROBE_COMPLETE;           /* nothing free: the root is the fixpoint */
        return finish();
    }
    const int32_t batch = gpap::probe_batch(e, 1, n_free, o.batch);
    if (batch <= 0) return e->sizing_status;           /* not one literal fits: engine_batch said why */
    Schedule s(e->fs->num_vars, assignment);
    bool queued = false;
    if (e->gpu->has_kernel(gpap::rebase_key(*e->fs).c_str())) {
        /* On the queue when it engages; a fold takes at most one block's literals. Its first
         * launch, where time matters, is the chunk it replaces (queue_blocks.hpp). */
        gpap::QueuedCall q(e);
        GPAP_TRY(q.begin(o.batch, n_free, 1, batch,
                         std::min<int64_t>(n_free, gpap::kQueueMaxJobs), true));
        if (q.engaged()) {
            queued = true;
            QueueRows rows(q, e->K);
            GPAP_TRY(drive(e, rows, s, o, clock, p.get()));
        }
    }
    if (!queued) {
        ChunkRows rows(e, batch);
        GPAP_TRY(drive(e, rows, s, o, clock, p.get()));
    }
    p->fixpoint.passes = s.passes();
    p->fixpoint.folds = s.folds();
    p->fixpoint.chased = s.chased();
    return finish();
}

}  // namespace

/* guard_entry: the formula's size sets the host containers the chase builds at its first fold
 * (gpap_internal.hpp). */
extern "C" gpap_status gpap_probe_fixpoint(gpap_engine *e, const gpap_probe_options *opts,
                                           gpap_probe **out) {
    if (!e || !out) return GPAP_ERR_ARG;
    return gpap::guard_entry("gpap_probe_fixpoint", [&] { return fixpoint_call(e, opts, out); });
}

extern "C" void gpap_probe_fixpoint_stats_get(const gpap_probe *p, gpap_fixpoint_stats *out) {
    if (!p || !out) return;
    *out = p->fixpoint;
}
