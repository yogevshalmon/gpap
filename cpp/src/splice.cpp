/* A change of an engine's clauses, built on the device (formula_change_splice): the new formula's
 * arrays are the old ones with a few items out and a few in, so the host uploads the change alone
 * and three support kernels (cpp/kernels/helpers.py, "a change of the clauses", which says what a
 * RUN is) write the new arrays from the old. Item for item they are the arrays the builder
 * (formula.cpp) and an upload give for the changed formula, which GPAP_SPLICE=check compares:
 * where the builder's order of anything changes, this file follows. */
#include "gpap_internal.hpp"

#include <algorithm>
#include <bitset>
#include <climits>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace gpap {
namespace {

/* What the host uploads for one change: int32 arrays, one after another. */
class Delta {
  public:
    /* Append `v`; where it starts. */
    int32_t put(const std::vector<int32_t> &v) {
        const size_t at = all.size();
        all.insert(all.end(), v.begin(), v.end());
        return (int32_t)at;
    }
    std::vector<int32_t> all;
};

/* The runs of one array, for `splice`. */
struct Runs {
    std::vector<int32_t> start, from;
    void add(int64_t s, int64_t f) {
        start.push_back((int32_t)s);
        from.push_back((int32_t)f);
    }
    /* The items first..first + n - 1 of the old array, but `gone` (numbers from `first` on,
     * ascending), from item `to` of the new one on; returns where they end. */
    int64_t keep(int64_t first, int64_t n, const std::vector<int32_t> &gone, int64_t to) {
        add(to, first);
        for (size_t k = 0; k < gone.size(); ++k) add(to + gone[k] - (int64_t)k, first + gone[k] + 1);
        return to + n - (int64_t)gone.size();
    }
    /* start, then from, as the kernel reads them. */
    std::vector<int32_t> table() const {
        std::vector<int32_t> t(start);
        t.insert(t.end(), from.begin(), from.end());
        return t;
    }
    int32_t size() const { return (int32_t)start.size(); }
};

/* The change of the occurrence lists: an entry goes for each literal of a removed clause, and one
 * comes for each literal of a new one, at the end of its list's binary or long part, where a
 * builder that sees the new clauses last puts it. Units have no entries. */
struct ListChange {
    int32_t n_runs = 0;                            /* occ_runs' records, at the delta's start */
    /* occ_shift's: the changed lists, the shift before each and after the last, and each one's
     * change of its binary part. */
    std::vector<int32_t> lists, before, own;
    std::vector<int32_t> added;                    /* the new entries, list by list */
};

/* What an occ_runs record's first number says. */
enum : int32_t { kFirstRun = 0, kBinaryEnd = 1, kListEnd = 2, kBinaryEntry = 3, kLongEntry = 4 };

/* One entry's change as a number that sorts: list << 33 | part << 31 | value, where a list takes
 * its binary part's removals and additions and then its long part's. The value of one that goes
 * is what finds it (kLongOut: the clause's number; kBinaryOut: INT32_MAX less the entries after
 * it in the binary part, which ascends with the position), of one that comes the entry (kBinaryIn:
 * without its tag). Among equal lists and parts the order they are made in counts, not the value. */
enum Part : uint64_t { kBinaryOut = 0, kBinaryIn = 1, kLongOut = 2, kLongIn = 3 };
inline uint64_t entry_change(int32_t list, Part part, int32_t value) {
    return (uint64_t)(uint32_t)list << 33 | part << 31 | (uint32_t)value;
}

/* Sort them by list and part, stably: one pass for every 11 bits of a list and its part. */
void sort_changes(std::vector<uint64_t> &v, int32_t num_vars) {
    if (v.size() < 512) {
        std::stable_sort(v.begin(), v.end(),
                         [](uint64_t a, uint64_t b) { return a >> 31 < b >> 31; });
        return;
    }
    int bits = 2;
    while ((2ll * num_vars) >> (bits - 2)) ++bits;
    std::vector<uint64_t> other(v.size());
    for (int at = 31; at < 31 + bits; at += 11) {
        size_t to[2049] = {0};
        for (const uint64_t x : v) ++to[((x >> at) & 2047) + 1];
        for (int d = 0; d < 2047; ++d) to[d + 1] += to[d];
        for (const uint64_t x : v) other[to[(x >> at) & 2047]++] = x;
        v.swap(other);
    }
}

/* For each binary clause of `gone` (places, ascending) and each of its two literals: how many
 * binary clauses after it hold the literal, which is how many entries follow its own in the
 * binary part of the list of the literal's negation. */
std::vector<int32_t> entries_after(const HostClauses &has, const std::vector<int32_t> &gone,
                                   int32_t num_vars) {
    std::vector<int32_t> after(2 * gone.size());
    if (gone.empty()) return after;
    std::vector<uint64_t> named(((size_t)(2ll * num_vars) + 63) / 64, 0);
    std::vector<int32_t> lits;
    for (const int32_t b : gone) lits.insert(lits.end(), has.pair(b), has.pair(b) + 2);
    std::sort(lits.begin(), lits.end());
    lits.erase(std::unique(lits.begin(), lits.end()), lits.end());
    for (const int32_t l : lits) named[(size_t)(l >> 6)] |= (uint64_t)1 << (l & 63);
    /* A named literal's rank in `lits` is its word's first plus the bits below its own: the walk
     * looks one up for every binary clause that shares a literal with a removed one. */
    std::vector<int32_t> first(named.size(), 0);
    for (size_t w = 1; w < named.size(); ++w)
        first[w] = first[w - 1] + (int32_t)std::bitset<64>(named[w - 1]).count();
    std::vector<int32_t> met(lits.size(), 0);
    size_t k = gone.size();
    for (int32_t b = has.num_bin() - 1; b >= gone.front(); --b) {
        const bool out = k > 0 && gone[k - 1] == b;
        for (size_t side = 0; side < 2; ++side) {
            const int32_t l = has.pair(b)[side];
            const size_t w = (size_t)(l >> 6);
            const uint64_t bit = (uint64_t)1 << (l & 63);
            if (!(named[w] & bit)) continue;
            int32_t &n = met[(size_t)first[w] + std::bitset<64>(named[w] & (bit - 1)).count()];
            if (out) after[2 * (k - 1) + side] = n;
            ++n;
        }
        if (out) --k;
    }
    return after;
}

/* Work out the lists' change, its runs' records written at the start of `delta`. `entries` are the
 * old lists', where the added ones' source starts. */
ListChange list_change(const FormulaState &old, const FormulaChange &g, int64_t entries,
                       Delta *delta) {
    const HostClauses &has = *old.clauses;
    std::vector<uint64_t> changes;
    const std::vector<int32_t> after = entries_after(has, g.gone_bin, old.num_vars);
    std::vector<int32_t> lens;
    lens.reserve(g.gone_long.size());
    for (const int32_t c : g.gone)
        if (is_long_clause(has.size(c))) lens.push_back(has.size(c));
    const std::vector<int32_t> lits = has.long_literals(g.gone_long, lens);
    changes.reserve(after.size() + lits.size() + g.lits.size());
    for (size_t i = 0; i < after.size(); ++i)
        changes.push_back(entry_change(has.pair(g.gone_bin[i / 2])[i % 2] ^ 1, kBinaryOut,
                                       INT32_MAX - after[i]));
    const int32_t *lit = lits.data();
    for (size_t i = 0; i < lens.size(); lit += lens[i++])
        for (int32_t j = 0; j < lens[i]; ++j)
            changes.push_back(entry_change(lit[j] ^ 1, kLongOut, g.gone_long[i]));
    lit = g.lits.data();
    int32_t number = old.num_long - (int32_t)g.gone_long.size();   /* the next new long clause's */
    for (const int32_t n : g.lens) {
        if (n == 2) {
            changes.push_back(entry_change(lit[0] ^ 1, kBinaryIn, lit[1]));
            changes.push_back(entry_change(lit[1] ^ 1, kBinaryIn, lit[0]));
        } else if (is_long_clause(n)) {
            for (int32_t j = 0; j < n; ++j)
                changes.push_back(entry_change(lit[j] ^ 1, kLongIn, number));
            ++number;
        }
        lit += n;
    }
    sort_changes(changes, old.num_vars);

    ListChange d;
    const size_t most = std::min(changes.size(), 2 * (size_t)old.num_vars);
    for (auto *v : {&d.lists, &d.own}) v->reserve(most);
    d.before.reserve(most + 1);
    d.added.reserve(g.lits.size());
    /* At most a run for each entry that goes and two for each that comes, and the first. */
    std::vector<int32_t> &records = delta->all;
    records.resize(5 * (1 + after.size() + lits.size() + 2 * g.lits.size()));
    int32_t *next = records.data();
    const auto run = [&](int32_t what, int32_t list, int32_t key, int64_t shift, int64_t source) {
        next[0] = what;
        next[1] = list;
        next[2] = key;
        next[3] = (int32_t)shift;
        next[4] = (int32_t)source;
        next += 5;
    };
    int64_t shift = 0;
    run(kFirstRun, 0, 0, 0, 0);
    for (size_t i = 0; i < changes.size();) {
        const uint64_t list = changes[i] >> 33;
        const int32_t l = (int32_t)list;
        const int64_t before = shift;
        int64_t own = 0;
        while (i < changes.size() && changes[i] >> 33 == list) {
            const uint64_t here = changes[i] >> 31;            /* the list and the part */
            const Part part = (Part)(here & 3);
            if (part == kBinaryOut || part == kLongOut) {
                const int32_t value = (int32_t)(changes[i++] & INT32_MAX);
                if (part == kBinaryOut) run(kBinaryEntry, l, INT32_MAX - value, shift--, -1);
                else run(kLongEntry, l, value, shift--, -1);
            } else {
                const int32_t what = part == kBinaryIn ? kBinaryEnd : kListEnd;
                const int32_t tag = part == kBinaryIn ? GPAP_OCC_BIN_TAG : 0;
                run(what, l, 0, shift, entries + (int64_t)d.added.size());
                for (; i < changes.size() && changes[i] >> 31 == here; ++i, ++shift)
                    d.added.push_back((int32_t)(changes[i] & INT32_MAX) | tag);
                run(what, l, 0, shift, -1);
            }
            if (part <= kBinaryIn) own = shift - before;
        }
        d.lists.push_back(l);
        d.before.push_back((int32_t)before);
        d.own.push_back((int32_t)own);
    }
    d.before.push_back((int32_t)shift);
    records.resize((size_t)(next - records.data()));
    d.n_runs = (int32_t)(records.size() / 5);
    return d;
}

}  // namespace

bool can_splice(const Gpu &gpu) {
    return gpu.has_kernel("occ_runs") && gpu.has_kernel("occ_shift") && gpu.has_kernel("splice");
}

gpap_status formula_change_splice(const FormulaState &old, MemHolder &mem, FormulaChange *g) {
    const HostClauses &has = *old.clauses;
    Gpu *gpu = old.dev->gpu.get();
    std::shared_ptr<FormulaState> F = formula_changed_state(old, *g);
    const int64_t entries = has.entries();
    Delta delta;
    const ListChange lists = list_change(old, *g, entries, &delta);
    const int32_t n_runs = lists.n_runs;
    const int32_t n_lists = (int32_t)lists.lists.size();
    const int64_t entries_now = entries + lists.before.back();

    /* The long clauses' words and marks close up and take the new ones at the end. */
    Runs words;
    words.add(words.keep(0, old.num_long, g->gone_long, 0), old.num_long);
    /* The pairs: the binaries that stay, the new ones, the units that stay (u, u), the new. */
    const int32_t n_bin = has.num_bin();
    std::vector<int32_t> new_pairs, new_units;
    const int32_t *lit = g->lits.data();
    for (const int32_t n : g->lens) {
        if (n == 2) {
            new_pairs.push_back(std::min(lit[0], lit[1]));
            new_pairs.push_back(std::max(lit[0], lit[1]));
        } else if (n == 1) {
            new_units.insert(new_units.end(), 2, lit[0]);
        }
        lit += n;
    }
    Runs pairs;
    const int64_t bins_in = (int64_t)new_pairs.size() / 2;
    const int64_t bins_end = pairs.keep(0, n_bin, g->gone_bin, 0);
    pairs.add(bins_end, old.n_pairs);
    pairs.add(pairs.keep(n_bin, has.num_units(), g->gone_unit, bins_end + bins_in),
              old.n_pairs + bins_in);
    new_pairs.insert(new_pairs.end(), new_units.begin(), new_units.end());

    const int32_t at_lists = delta.put(lists.lists);
    delta.put(lists.before);
    delta.put(lists.own);
    const int32_t at_gone = delta.put(g->gone_long), at_added = delta.put(lists.added);
    const int32_t at_words = delta.put(words.table()), at_new_words = delta.put(g->words);
    const int32_t at_pairs = delta.put(pairs.table()), at_new_pairs = delta.put(new_pairs);
    /* A new clause's mark: 0, or that of the clause it stands for, still among the old. */
    Runs marks = words;
    int32_t at_marks = 0, at_new_marks = 0;
    if (old.clause_marks.ptr) {
        for (size_t i = 0; i < g->mark_of.size(); ++i)
            marks.add((int64_t)words.start.back() + (int64_t)i, g->mark_of[i]);
        at_marks = delta.put(marks.table());
        at_new_marks = delta.put(std::vector<int32_t>((size_t)g->new_long, 0));
    }
    /* Every number the kernels add up is an int32: a change past that is the rebuild's. */
    if (delta.all.size() > INT32_MAX / 2 ||
        entries + (int64_t)lists.added.size() > INT32_MAX ||
        old.n_pairs + (int64_t)new_pairs.size() / 2 > INT32_MAX) {
        set_error("a change of %zu literals is too large to splice", lists.added.size());
        return GPAP_ERR_MEMORY;
    }

    DevBuf up, runs;                       /* the change, and the lists' runs once found */
    const size_t word = sizeof(int32_t);
    GPAP_TRY(up.reserve(mem, delta.all.size() * word));
    GPAP_TRY(runs.reserve(mem, (2 * (size_t)n_runs + 1) * word));
    const size_t num_lits = 2 * (size_t)old.num_vars;
    const int32_t pw = old.pw();
    GPAP_TRY(F->occ_off.reserve(F->mem, (num_lits + 1) * word));
    GPAP_TRY(F->occ_mid.reserve(F->mem, num_lits * word));
    GPAP_TRY(F->occ_cls.reserve(F->mem, (size_t)entries_now * word));
    GPAP_TRY(F->pair_check.reserve(F->mem, 2 * (size_t)F->n_pairs * word));
    GPAP_TRY(F->packed_flushed.reserve(F->mem, (size_t)F->num_long * (size_t)pw * word));
    GPAP_TRY(F->abits_flushed.reserve(F->mem, (size_t)old.nw * word));
    if (old.clause_marks.ptr)
        GPAP_TRY(F->clause_marks.reserve(F->mem, (size_t)F->num_long * word));

    GPAP_TRY(gpu->upload(up.ptr, delta.all.data(), delta.all.size() * word));
    GPAP_TRY(runs.zero());
    GPAP_TRY(gpu->run("occ_runs", n_runs, 1,
                      {buf(old.occ_off), buf(old.occ_mid), buf(old.occ_cls), buf(up), buf(runs),
                       i32(n_runs), i32(0)}));
    GPAP_TRY(gpu->run("occ_shift", 1, (int64_t)num_lits + 1,
                      {buf(old.occ_off), buf(old.occ_mid), buf(F->occ_off), buf(F->occ_mid),
                       buf(up), i32((int32_t)num_lits), i32(n_lists), i32(at_lists)}));
    /* `n` items of 1 << wide int32 of `dst`, from `src` and the additions at `at_add`. */
    const auto splice = [&](const DevBuf &dst, const DevBuf &src, int64_t n, int64_t n_old,
                            const DevBuf &table, int32_t size, int32_t at, int32_t at_add,
                            int32_t gone, int32_t wide) {
        return gpu->run("splice", 1, n << wide,
                        {buf(dst), buf(src), buf(up), buf(table), i32((int32_t)n),
                         i32((int32_t)n_old), i32(size), i32(at), i32(at_add), i32(at_gone),
                         i32(gone), i32(wide)});
    };
    GPAP_TRY(splice(F->occ_cls, old.occ_cls, entries_now, entries, runs, n_runs, 0, at_added,
                    (int32_t)g->gone_long.size(), 0));
    GPAP_TRY(splice(F->packed_flushed, old.packed_flushed, F->num_long, old.num_long, up,
                    words.size(), at_words, at_new_words, 0, pw == 2 ? 1 : 0));
    GPAP_TRY(splice(F->pair_check, old.pair_check, F->n_pairs, old.n_pairs, up, pairs.size(),
                    at_pairs, at_new_pairs, 0, 1));
    if (old.clause_marks.ptr)
        GPAP_TRY(splice(F->clause_marks, old.clause_marks, F->num_long, old.num_long, up,
                        marks.size(), at_marks, at_new_marks, 0, 0));
    GPAP_TRY(gpu->copy(F->abits_flushed.ptr, old.abits_flushed.ptr, (size_t)old.nw * word));
    int32_t missing = 0;
    GPAP_TRY(gpu->download(&missing, runs.ptr, 2 * (size_t)n_runs * word, word));
    if (missing) {                         /* the host's record is not what the device holds: a
                                            * binary entry goes by its place, so only a long
                                            * one shows it */
        set_error("a removed clause is not in the engine's occurrence lists: the host's record of "
                  "the clauses and the device's lists differ");
        return GPAP_ERR_ARG;
    }
    g->state = std::move(F);
    return GPAP_OK;
}

}  // namespace gpap
