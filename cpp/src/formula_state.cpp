/* The formula's side of an engine (gpap_internal.hpp, FormulaState): its upload, and a change of
 * its clauses, for gpap_engine_add_clauses and gpap_engine_update_clauses, which build a new
 * state beside the old one and swap it in: the plan both ways of building share, and the way that
 * builds on the host. The way that builds on the device is splice.cpp. */
#include "gpap_internal.hpp"

#include <algorithm>
#include <climits>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using gpap::get_error;
using gpap::set_error;

namespace {

/* Upload `n` bytes into one of the formula's buffers, counted on the formula's holder. */
gpap_status put(gpap::FormulaState &F, gpap::DevBuf &dst, const void *host, size_t n) {
    GPAP_TRY(dst.reserve(F.mem, n));
    if (n) GPAP_TRY(F.dev->gpu->upload(dst.ptr, host, n));
    return GPAP_OK;
}

}  // namespace

gpap::FormulaState::~FormulaState() {
    if (dev && dev->gpu) dev->gpu->make_current();   /* the buffers free themselves on it */
}

gpap_status gpap::formula_state_upload(const std::shared_ptr<Device> &dev, const gpap_formula *f,
                                       int32_t shift, bool with_init,
                                       std::shared_ptr<FormulaState> *out) {
    /* Freed on every early return: its buffers give their bytes back as it goes. */
    auto F = std::make_shared<FormulaState>();
    F->dev = dev;
    F->mem.gpu = dev->gpu.get();
    F->mem.account = dev->account;
    F->num_vars = f->num_vars;
    F->num_clauses = f->num_clauses;
    F->num_long = f->num_long;
    F->shift = shift;
    F->has_empty_clause = f->has_empty_clause;
    F->nw = std::max(1, (2 * f->num_vars + 31) / 32);

    GPAP_TRY(put(*F, F->occ_off, f->occ_offsets.data(), f->occ_offsets.size() * sizeof(int32_t)));
    GPAP_TRY(put(*F, F->occ_mid, f->occ_mid.data(), f->occ_mid.size() * sizeof(int32_t)));
    GPAP_TRY(put(*F, F->occ_cls, f->occ_clauses.data(), f->occ_clauses.size() * sizeof(int32_t)));
    if (with_init) {
        if (shift == f->shift) {
            GPAP_TRY(put(*F, F->packed_init, f->packed_init.data(),
                         f->packed_init.size() * sizeof(int32_t)));
        } else {   /* a pinned layout: re-pack the LONG clauses from sizes + sums */
            std::vector<int32_t> pk;
            pack_long_init(f, shift, pk);
            GPAP_TRY(put(*F, F->packed_init, pk.data(), pk.size() * sizeof(int32_t)));
        }
    }
    /* Soundness pairs: binaries plus every unit u as (u, u), since none carries a word. */
    std::vector<int32_t> pairs;
    pairs.reserve(f->bin_pairs.size() + 2 * f->unit_lits.size());
    pairs.insert(pairs.end(), f->bin_pairs.begin(), f->bin_pairs.end());
    for (int32_t u : f->unit_lits) {
        pairs.push_back(u);
        pairs.push_back(u);
    }
    F->n_pairs = (int32_t)(pairs.size() / 2);
    GPAP_TRY(put(*F, F->pair_check, pairs.data(), pairs.size() * sizeof(int32_t)));
    *out = std::move(F);
    return GPAP_OK;
}

/* ------------------------------------------------------------------ changing a formula */

/* An id refused here is a caller's that lost track of its ids. */
gpap_status gpap::formula_find_ids(const FormulaState &F, const char *what, const int64_t *ids,
                                   int64_t n, std::vector<int32_t> *at) {
    at->resize((size_t)n);
    std::vector<std::pair<int32_t, int64_t>> named;      /* (position, where the caller lists it) */
    named.reserve((size_t)n);
    int64_t bad = n;                                     /* the first id to refuse */
    for (int64_t i = 0; i < bad; ++i) {
        const int32_t c = F.clauses->at(ids[i]);
        if (c < 0) bad = i;
        else named.emplace_back((*at)[(size_t)i] = c, i);
    }
    std::sort(named.begin(), named.end());
    int64_t twice = bad;
    for (size_t i = 1; i < named.size(); ++i)
        if (named[i].first == named[i - 1].first) twice = std::min(twice, named[i].second);
    if (twice < bad) {
        set_error("%s: the id %lld is listed twice", what, (long long)ids[twice]);
        return GPAP_ERR_ARG;
    }
    if (bad < n) {
        const bool given = ids[bad] >= 0 && ids[bad] < F.clauses->next_id();
        set_error(given ? "%s: the clause with the id %lld was removed before"
                        : "%s: no clause has the id %lld", what, (long long)ids[bad]);
        return GPAP_ERR_ARG;
    }
    return GPAP_OK;
}

namespace {

/* The new clauses as the builder takes a formula's own (formula.cpp, pass 1): each the set of its
 * literals, the first of a repeated one kept, and an empty clause flagged and left out. */
gpap_status take_clauses(const char *what, int32_t num_vars, const int32_t *flat,
                         const int32_t *lens, int32_t n, gpap::FormulaChange *g) {
    std::vector<uint64_t> seen(((size_t)(2ll * num_vars) + 63) / 64, 0);
    const auto bit = [](int32_t l) { return (uint64_t)1 << (l & 63); };
    for (int32_t c = 0; c < n; ++c) {
        if (lens[c] < 0) {
            set_error("%s: clause %d has negative length %d", what, c, lens[c]);
            return GPAP_ERR_ARG;
        }
        const size_t from = g->lits.size();
        for (int32_t i = 0; i < lens[c]; ++i, ++flat) {
            const int32_t l = (int32_t)gpap::lit_index_from_dimacs(*flat, num_vars);
            if (l < 0) {                               /* 0, or a variable past num_vars */
                set_error("%s: literal %d out of range for num_vars=%d", what, *flat, num_vars);
                return GPAP_ERR_ARG;
            }
            if (seen[(size_t)(l >> 6)] & bit(l)) continue;
            seen[(size_t)(l >> 6)] |= bit(l);
            g->lits.push_back(l);
        }
        for (size_t i = from; i < g->lits.size(); ++i) seen[(size_t)(g->lits[i] >> 6)] = 0;
        const int32_t k = (int32_t)(g->lits.size() - from);
        if (k == 0) g->has_empty_clause = true;
        else g->lens.push_back(k);
        g->new_long += gpap::is_long_clause(k) ? 1 : 0;
    }
    return GPAP_OK;
}

}  // namespace

gpap_status gpap::formula_change_plan(const FormulaState &old, const char *what,
                                      const int64_t *remove, int32_t n_remove,
                                      const int32_t *flat_lits, const int32_t *clause_lens,
                                      int32_t n_add, bool in_place, FormulaChange *g) {
    if (!old.clauses || !old.flush_ready) {
        set_error("%s: the engine has no built formula to change", what);
        return GPAP_ERR_ARG;
    }
    HostClauses &has = *old.clauses;
    std::vector<int32_t> at;
    GPAP_TRY(formula_find_ids(old, what, remove, n_remove, &at));
    GPAP_TRY(take_clauses(what, old.num_vars, flat_lits, clause_lens, n_add, g));
    /* N never changes, so neither does the layout (packed_shift): a clause past its count
     * field is refused. The engine's layout, which may be a pin, not the one the builder would
     * pick; the int64 word counts every clause. */
    const int32_t longest =
        g->lens.empty() ? 0 : *std::max_element(g->lens.begin(), g->lens.end());
    if (longest > packed_max_len(old.shift)) {
        set_error("%s: a clause of %d literals does not fit the engine's "
                  "packed word (an int32 word split %d|%d counts at most %d). An engine "
                  "created with force_shift=%d, the int64 word, takes it", what,
                  longest, old.shift, 32 - old.shift, packed_max_len(old.shift), kWideShift);
        return GPAP_ERR_ENVELOPE;
    }
    g->gone = at;
    std::sort(g->gone.begin(), g->gone.end());
    int64_t lits = has.total_lits() + (int64_t)g->lits.size();
    for (const int32_t c : g->gone) {
        const int32_t n = has.size(c);
        (is_long_clause(n) ? g->gone_long : n == 2 ? g->gone_bin : g->gone_unit)
            .push_back(has.place(c));
        lits -= n;
    }
    const int64_t n_after = (int64_t)old.num_clauses - n_remove + (int64_t)g->lens.size();
    if (n_after > INT32_MAX || lits > INT32_MAX) {
        set_error("%s: %lld clauses with %lld literals exceed the int32 clause index or list "
                  "offsets", what, (long long)n_after, (long long)lits);
        return GPAP_ERR_ARG;
    }
    if (in_place && old.clause_marks.ptr)     /* a long new clause was cut from a longer one */
        for (int32_t i = 0; i < n_add; ++i)
            if (is_long_clause(g->lens[(size_t)i])) g->mark_of.push_back(has.place(at[(size_t)i]));

    /* What the new clauses are under the baseline: read off its assignment. A word is the count
     * and the sum of the literals not yet false: each falsified literal takes 1 + (its index <<
     * shift) off its clause's word. */
    const size_t pw = (size_t)old.pw();                    /* int32 per packed word */
    g->words.resize((size_t)g->new_long * pw);
    g->conflict = g->has_empty_clause;
    if (!g->lens.empty()) {
        std::vector<int32_t> bits((size_t)old.nw);
        GPAP_TRY(old.dev->gpu->download(bits.data(), old.abits_flushed.ptr, 0,
                                        (size_t)old.nw * sizeof(int32_t)));
        const auto is_true = [&](int32_t l) {
            return (((uint32_t)bits[(size_t)(l >> 5)] >> (l & 31)) & 1u) != 0;
        };
        const int32_t *lit = g->lits.data();
        size_t word = 0;
        for (const int32_t k : g->lens) {
            uint32_t count = 0, sum = 0;
            bool satisfied = false;
            int32_t open = -1;
            for (int32_t i = 0; i < k; ++i) {
                const int32_t l = lit[i];
                if (is_true(l)) satisfied = true;
                if (!is_true(l ^ 1)) {
                    ++count;
                    sum += (uint32_t)l;
                    open = l;
                }
            }
            if (is_long_clause(k)) packed_put(g->words.data() + pw * word++, old.shift, count, sum);
            if (!satisfied) {
                if (count == 0) g->conflict = true;
                else if (count == 1) g->forced.push_back(open);
            }
            lit += k;
        }
    }
    has.make_room(*g);
    return GPAP_OK;
}

std::shared_ptr<gpap::FormulaState> gpap::formula_changed_state(const FormulaState &old,
                                                                const FormulaChange &g) {
    auto F = std::make_shared<FormulaState>();
    F->dev = old.dev;
    F->mem.gpu = old.dev->gpu.get();
    F->mem.account = old.dev->account;
    F->num_vars = old.num_vars;
    F->nw = old.nw;
    F->shift = old.shift;
    F->num_clauses = old.num_clauses + (int32_t)g.lens.size() - (int32_t)g.gone.size();
    F->num_long = old.num_long + g.new_long - (int32_t)g.gone_long.size();
    F->n_pairs = F->num_clauses - F->num_long;
    /* The builder drops empty clauses and only flags them, and an unsat formula stays unsat. */
    F->has_empty_clause = old.has_empty_clause || g.has_empty_clause;
    F->flush_conflict = old.flush_conflict || g.conflict || F->has_empty_clause;
    F->flush_ready = 1;
    return F;
}

/* The clauses that stay, in their order, then the new, through the builder and uploaded whole; the
 * words and the marks of the clauses that stay are read back and move with them. */
gpap_status gpap::formula_change_rebuild(const FormulaState &old, FormulaChange *g) {
    Gpu *gpu = old.dev->gpu.get();
    std::vector<int32_t> flat, lens;
    old.clauses->write_out(&flat, &lens);
    size_t from = 0, to = 0, c = 0, next = 0;
    for (size_t i = 0; i < lens.size(); ++i) {             /* close the gaps in place */
        const size_t k = (size_t)lens[i];
        if (next < g->gone.size() && (size_t)g->gone[next] == i) {
            ++next;
        } else {
            std::copy(flat.begin() + (ptrdiff_t)from, flat.begin() + (ptrdiff_t)(from + k),
                      flat.begin() + (ptrdiff_t)to);
            to += k;
            lens[c++] = (int32_t)k;
        }
        from += k;
    }
    flat.resize(to);
    lens.resize(c);
    for (const int32_t l : g->lits) flat.push_back(dimacs_from_lit_index(l));
    lens.insert(lens.end(), g->lens.begin(), g->lens.end());
    gpap_formula *raw = nullptr;
    static const int32_t kNothing = 0;                     /* the builder wants a pointer */
    GPAP_TRY(gpap_formula_from_clauses(old.num_vars, flat.empty() ? &kNothing : flat.data(),
                                       lens.empty() ? &kNothing : lens.data(),
                                       (int32_t)lens.size(), &raw));
    const std::unique_ptr<gpap_formula> built(raw);
    std::shared_ptr<FormulaState> want = formula_changed_state(old, *g), F;
    if (built->num_clauses != want->num_clauses || built->num_long != want->num_long) {
        set_error("the rebuilt formula is not the old clauses that stay and the new ones (%d long "
                  "of %d clauses, expected %d of %d)", built->num_long, built->num_clauses,
                  want->num_long, want->num_clauses);
        return GPAP_ERR_ARG;
    }
    GPAP_TRY(formula_state_upload(old.dev, built.get(), old.shift, /*with_init=*/false, &F));
    F->has_empty_clause = want->has_empty_clause;
    F->flush_conflict = want->flush_conflict;
    F->flush_ready = 1;

    /* One int32 array with `unit` a long clause: the old clauses' without the removed ones, then
     * the new ones' `add`. */
    const auto moved = [&](const DevBuf &src, size_t unit, const std::vector<int32_t> &add,
                           DevBuf &dst) -> gpap_status {
        std::vector<int32_t> v((size_t)old.num_long * unit);
        if (!v.empty()) GPAP_TRY(gpu->download(v.data(), src.ptr, 0, v.size() * sizeof(int32_t)));
        std::vector<int32_t> of_new;                       /* before the old ones close up */
        if (&src == &old.clause_marks)
            for (const int32_t p : g->mark_of) of_new.push_back(v[(size_t)p]);
        size_t w = 0, k = 0;
        for (size_t p = 0; p < (size_t)old.num_long; ++p) {
            if (k < g->gone_long.size() && (size_t)g->gone_long[k] == p) {
                ++k;
                continue;
            }
            if (w != p) std::copy_n(v.begin() + (ptrdiff_t)(p * unit), unit,
                                    v.begin() + (ptrdiff_t)(w * unit));
            ++w;
        }
        v.resize(w * unit);
        v.insert(v.end(), of_new.empty() ? add.begin() : of_new.begin(),
                 of_new.empty() ? add.end() : of_new.end());
        return put(*F, dst, v.data(), v.size() * sizeof(int32_t));
    };
    GPAP_TRY(moved(old.packed_flushed, (size_t)old.pw(), g->words, F->packed_flushed));
    if (old.clause_marks.ptr)
        GPAP_TRY(moved(old.clause_marks, 1, std::vector<int32_t>((size_t)g->new_long, 0),
                       F->clause_marks));
    const size_t bits = (size_t)old.nw * sizeof(int32_t);
    GPAP_TRY(F->abits_flushed.reserve(F->mem, bits));
    GPAP_TRY(gpu->copy(F->abits_flushed.ptr, old.abits_flushed.ptr, bits));
    g->state = std::move(F);
    return GPAP_OK;
}

namespace {

/* Splice::CHECK: the same int32 on the device in two states' buffers? */
gpap_status same_array(gpap::Gpu *gpu, const char *name, const gpap::DevBuf &a,
                       const gpap::DevBuf &b) {
    std::vector<int32_t> x(a.bytes / sizeof(int32_t)), y(b.bytes / sizeof(int32_t));
    if (!x.empty()) GPAP_TRY(gpu->download(x.data(), a.ptr, 0, a.bytes));
    if (!y.empty()) GPAP_TRY(gpu->download(y.data(), b.ptr, 0, b.bytes));
    const size_t n = std::min(x.size(), y.size());
    size_t i = 0;
    while (i < n && x[i] == y[i]) ++i;
    if (i == n && x.size() == y.size()) return GPAP_OK;
    set_error("GPAP_SPLICE=check: %s differs from the rebuilt formula's at %zu of %zu (%zu there): "
              "%d for %d", name, i, x.size(), y.size(), i < x.size() ? x[i] : 0,
              i < y.size() ? y[i] : 0);
    return GPAP_ERR_ARG;
}

}  // namespace

gpap_status gpap::formula_change_build(const FormulaState &old, Splice how, MemHolder &mem,
                                       FormulaChange *g) {
    Gpu *gpu = old.dev->gpu.get();
    if (how == Splice::CHECK && !can_splice(*gpu)) {
        set_error("GPAP_SPLICE=check: the %s backend has no kernels to change a formula with, so "
                  "there is nothing to compare", gpu->backend());
        return GPAP_ERR_KERNEL;
    }
    if (how == Splice::OFF || !can_splice(*gpu)) return formula_change_rebuild(old, g);
    const gpap_status st = formula_change_splice(old, mem, g);
    if (st == GPAP_ERR_MEMORY && how == Splice::ON)        /* the change's own upload took the room */
        return formula_change_rebuild(old, g);
    if (st != GPAP_OK || how == Splice::ON) return st;
    const std::shared_ptr<FormulaState> made = std::move(g->state);
    GPAP_TRY(formula_change_rebuild(old, g));
    const FormulaState &want = *g->state;
    GPAP_TRY(same_array(gpu, "occ_off", made->occ_off, want.occ_off));
    GPAP_TRY(same_array(gpu, "occ_mid", made->occ_mid, want.occ_mid));
    GPAP_TRY(same_array(gpu, "occ_cls", made->occ_cls, want.occ_cls));
    GPAP_TRY(same_array(gpu, "packed_flushed", made->packed_flushed, want.packed_flushed));
    GPAP_TRY(same_array(gpu, "abits_flushed", made->abits_flushed, want.abits_flushed));
    GPAP_TRY(same_array(gpu, "pair_check", made->pair_check, want.pair_check));
    GPAP_TRY(same_array(gpu, "clause_marks", made->clause_marks, want.clause_marks));
    g->state = made;
    return GPAP_OK;
}

gpap_status gpap::formula_host_lists(const FormulaState &F, std::unique_ptr<gpap_formula> *read,
                                     const gpap_formula **out) {
    *out = F.clauses->lists();
    if (*out) return GPAP_OK;
    std::unique_ptr<gpap_formula> f(new gpap_formula());
    f->num_vars = F.num_vars;
    f->num_long = F.num_long;
    const auto fetch = [&](std::vector<int32_t> &v, size_t n, const DevBuf &b) -> gpap_status {
        v.resize(n);
        return n ? F.dev->gpu->download(v.data(), b.ptr, 0, n * sizeof(int32_t)) : GPAP_OK;
    };
    const size_t num_lits = 2 * (size_t)F.num_vars;
    GPAP_TRY(fetch(f->occ_offsets, num_lits + 1, F.occ_off));
    GPAP_TRY(fetch(f->occ_mid, num_lits, F.occ_mid));
    GPAP_TRY(fetch(f->occ_clauses, (size_t)F.clauses->entries(), F.occ_cls));
    *read = std::move(f);
    *out = read->get();
    return GPAP_OK;
}

/* ------------------------------------------------------------------ the clauses' marks */

int64_t gpap::formula_marks_bytes(const FormulaState &F) {
    return F.clause_marks.ptr ? 0 : (int64_t)F.num_long * (int64_t)sizeof(int32_t);
}

gpap_status gpap::formula_marks_ready(FormulaState &F) {
    const int64_t bytes = formula_marks_bytes(F);
    if (bytes == 0) return GPAP_OK;               /* there, or no clause to mark */
    GPAP_TRY(F.clause_marks.reserve(F.mem, (size_t)bytes));
    const gpap_status st = F.clause_marks.zero();
    if (st != GPAP_OK) F.clause_marks.release();  /* never marks nobody wrote */
    return st;
}
