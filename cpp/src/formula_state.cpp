/* The formula's side of an engine (gpap_internal.hpp, FormulaState): its upload, and the one way
 * it changes shape, for gpap_engine_add_clauses and gpap_engine_update_clauses, which build a new
 * state beside the old one and swap it in. */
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
    F->num_bin = f->num_bin;
    F->shift = shift;
    F->total_lits = f->total_lits;
    F->max_clause_len = f->max_clause_len;
    F->has_empty_clause = f->has_empty_clause;
    F->next_clause_id = f->num_clauses;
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
    F->pair_host = std::move(pairs);   /* the SAME list, not a second copy */
    /* Host side of gpap_sat_rows' original-order synthesis (the formula outlives f). */
    F->sat_src_host = f->sat_src;
    *out = std::move(F);
    return GPAP_OK;
}

gpap_status gpap::formula_state_keep_host(FormulaState &F, const gpap_formula *f) {
    return guard_entry("gpap_engine_create", [&]() -> gpap_status {
        std::unique_ptr<gpap_formula> copy(new gpap_formula(*f));
        copy->packed_init.clear();            /* only a first flush reads it */
        copy->packed_init.shrink_to_fit();
        F.host = std::move(copy);
        return GPAP_OK;
    });
}

/* ------------------------------------------------------------------ changing a formula */

int32_t gpap::FormulaState::clause_at(int64_t id) const {
    if (id < 0 || id >= next_clause_id) return -1;
    if (ids_are_positions()) return (int32_t)id;
    const auto it = std::lower_bound(clause_ids.begin(), clause_ids.end(), id);
    return it != clause_ids.end() && *it == id ? (int32_t)(it - clause_ids.begin()) : -1;
}

bool gpap::FormulaState::clause_is(int32_t c, const int32_t *lits, int64_t n) const {
    if (n != host->clause_sizes[(size_t)c]) return false;
    std::vector<int32_t> given((size_t)n);
    for (int64_t i = 0; i < n; ++i)
        given[(size_t)i] = (int32_t)lit_index_from_dimacs(lits[i], num_vars);
    std::sort(given.begin(), given.end());
    if (std::adjacent_find(given.begin(), given.end()) != given.end()) return false;
    const int32_t word = host->sat_src[(size_t)c];
    if (word < 0) {                              /* a unit (u, u) or a binary, in order */
        const int32_t *pair = &pair_host[(size_t)(2 * (-word - 1))];
        return given.front() == pair[0] && given.back() == pair[1];
    }
    /* As many distinct literals as the clause has, each one of its own: the long part of the list
     * a literal's negation walks holds the clauses the literal is in, ascending. */
    for (const int32_t l : given) {
        const auto list = host->occ_clauses.begin();
        if (!std::binary_search(list + host->occ_mid[(size_t)(l ^ 1)],
                                list + host->occ_offsets[(size_t)(l ^ 1) + 1], word))
            return false;
    }
    return true;
}

/* An id refused here is a caller's that lost track of its ids. */
gpap_status gpap::formula_mark_ids(const FormulaState &F, const char *what, const int64_t *ids,
                                   int64_t n, std::vector<char> *gone) {
    gone->assign((size_t)F.num_clauses, 0);
    for (int64_t i = 0; i < n; ++i) {
        const int32_t c = F.clause_at(ids[i]);
        if (c < 0) {
            const bool given = ids[i] >= 0 && ids[i] < F.next_clause_id;
            set_error(given ? "%s: the clause with the id %lld was removed before"
                            : "%s: no clause has the id %lld", what, (long long)ids[i]);
            return GPAP_ERR_ARG;
        }
        if ((*gone)[(size_t)c]) {
            set_error("%s: the id %lld is listed twice", what, (long long)ids[i]);
            return GPAP_ERR_ARG;
        }
        (*gone)[(size_t)c] = 1;
    }
    return GPAP_OK;
}

gpap_status gpap::formula_change_plan(const FormulaState &old, const char *what,
                                      const int64_t *remove, int32_t n_remove,
                                      const int32_t *flat_lits, const int32_t *clause_lens,
                                      int32_t n_add, bool in_place, FormulaChange *g) {
    const gpap_formula *h = old.host.get();
    if (!h || !old.flush_ready) {
        set_error("%s: the engine has no built formula to change", what);
        return GPAP_ERR_ARG;
    }
    std::vector<char> gone;
    GPAP_TRY(formula_mark_ids(old, what, remove, n_remove, &gone));
    /* The new clauses alone through the builder: every literal checked, each clause taken as the
     * set of its literals and an empty one flagged, exactly as the formula's own were. */
    gpap_formula *raw = nullptr;
    gpap_status st = gpap_formula_from_clauses(old.num_vars, flat_lits, clause_lens, n_add, &raw);
    if (st != GPAP_OK) {
        const std::string why = get_error();
        set_error("%s: %s", what, why.c_str());
        return st;
    }
    std::unique_ptr<gpap_formula> add(raw);
    /* N never changes, so neither does the layout (packed_shift): a clause past its count
     * field is refused. The engine's layout, which may be a pin, not the one the builder would
     * pick; the int64 word counts every clause. */
    if (add->max_clause_len > packed_max_len(old.shift)) {
        set_error("%s: a clause of %d literals does not fit the engine's "
                  "packed word (an int32 word split %d|%d counts at most %d). An engine "
                  "created with force_shift=%d, the int64 word, takes it", what,
                  add->max_clause_len, old.shift, 32 - old.shift, packed_max_len(old.shift),
                  kWideShift);
        return GPAP_ERR_ENVELOPE;
    }
    const int32_t n_kept = old.num_clauses - n_remove;
    if ((int64_t)n_kept + add->num_clauses > INT32_MAX) {
        set_error("%s: %d + %d clauses exceed the int32 clause index", what, n_kept,
                  add->num_clauses);
        return GPAP_ERR_ARG;
    }

    /* The old clauses that stay, in their order, then the new, through the builder: a rebuild's
     * formula. The gaps close in place, since a clause only ever moves down. */
    int64_t n_old = 0, n_new = 0;
    GPAP_TRY(gpap_formula_clauses(h, nullptr, &n_old));
    GPAP_TRY(gpap_formula_clauses(add.get(), nullptr, &n_new));
    std::vector<int32_t> flat((size_t)(n_old + n_new));
    if (n_old) GPAP_TRY(gpap_formula_clauses(h, flat.data(), nullptr));
    std::vector<int32_t> lens;
    lens.reserve((size_t)n_kept + add->clause_sizes.size());
    int64_t from = 0, kept_lits = 0;
    int32_t kept_long = 0;
    for (int32_t c = 0; c < old.num_clauses; ++c) {
        const int32_t k = h->clause_sizes[(size_t)c];
        if (!gone[(size_t)c]) {
            if (kept_lits != from)
                std::memmove(&flat[(size_t)kept_lits], &flat[(size_t)from],
                             (size_t)k * sizeof(int32_t));
            kept_lits += k;
            kept_long += is_long_clause(k) ? 1 : 0;
            lens.push_back(k);
        }
        from += k;
    }
    if (n_new) GPAP_TRY(gpap_formula_clauses(add.get(), flat.data() + kept_lits, nullptr));
    lens.insert(lens.end(), add->clause_sizes.begin(), add->clause_sizes.end());
    gpap_formula *built = nullptr;
    st = gpap_formula_from_clauses(old.num_vars, flat.data(), lens.data(), (int32_t)lens.size(),
                                   &built);
    if (st != GPAP_OK) {
        const std::string why = get_error();
        set_error("%s: %s", what, why.c_str());
        return st;
    }
    g->built.reset(built);
    /* Empty clauses are dropped by the builder and only flagged: carry both formulas' flags. */
    g->built->has_empty_clause |= h->has_empty_clause | add->has_empty_clause;
    g->built->support = h->support;
    g->built->packed_init.clear();            /* only a first flush reads it (FormulaState) */
    g->built->packed_init.shrink_to_fit();
    if (g->built->num_long != kept_long + add->num_long ||
        g->built->num_clauses != n_kept + add->num_clauses) {
        set_error("%s: the rebuilt formula is not the old clauses that stay and the new ones "
                  "(%d long / %d clauses, expected %d / %d)", what, g->built->num_long,
                  g->built->num_clauses, kept_long + add->num_long, n_kept + add->num_clauses);
        return GPAP_ERR_ARG;
    }

    /* The ids: a clause keeps its own, the new ones take the next. No list while ids are still
     * positions, which the first removal ends for good (ids_are_positions). */
    g->next_clause_id = old.next_clause_id + add->num_clauses;
    if (g->next_clause_id != g->built->num_clauses) {
        g->clause_ids.reserve((size_t)g->built->num_clauses);
        for (int32_t c = 0; c < old.num_clauses; ++c)
            if (!gone[(size_t)c]) g->clause_ids.push_back(old.clause_id(c));
        for (int64_t id = old.next_clause_id; id < g->next_clause_id; ++id)
            g->clause_ids.push_back(id);
    }

    /* The old baseline row, read once: the words of the clauses that stay carry over, and the new
     * clauses' words and the literals they force are read off its assignment. It is a fixpoint of
     * the clauses that stay too, so removing one needs no propagation. */
    Gpu *gpu = old.dev->gpu.get();
    const size_t pw = (size_t)old.pw();                    /* int32 per packed word */
    g->words.reserve((size_t)std::max(old.num_long, g->built->num_long) * pw);
    g->words.resize((size_t)old.num_long * pw);
    g->bits.assign((size_t)old.nw, 0);
    if (old.num_long)
        GPAP_TRY(gpu->download(g->words.data(), old.packed_flushed.ptr, 0,
                               (size_t)old.num_long * pw * sizeof(int32_t)));
    GPAP_TRY(gpu->download(g->bits.data(), old.abits_flushed.ptr, 0,
                           (size_t)old.nw * sizeof(int32_t)));
    /* The marks go with their clauses. A new clause has none (0), or, in place of an old one, that
     * clause's: it says more, so whatever the old one was used for it does too. */
    std::vector<int32_t> new_marks;
    if (old.clause_marks.ptr) {
        g->marks.resize((size_t)old.num_long);
        GPAP_TRY(gpu->download(g->marks.data(), old.clause_marks.ptr, 0,
                               (size_t)old.num_long * sizeof(int32_t)));
        for (int32_t c = 0; c < add->num_clauses; ++c) {
            if (!is_long_clause(add->clause_sizes[(size_t)c])) continue;
            const int32_t src = in_place ? h->sat_src[(size_t)old.clause_at(remove[c])] : -1;
            new_marks.push_back(src >= 0 ? g->marks[(size_t)src] : 0);
        }
    }
    if (kept_long != old.num_long) {
        /* The long clauses that stay, in clause order, as the builder numbers them. */
        size_t to = 0;
        for (int32_t c = 0; c < old.num_clauses; ++c) {
            const int32_t src = h->sat_src[(size_t)c];     /* its word, < 0 where it has none */
            if (src < 0 || gone[(size_t)c]) continue;
            std::memmove(&g->words[to * pw], &g->words[(size_t)src * pw],
                         pw * sizeof(int32_t));
            if (!g->marks.empty()) g->marks[to] = g->marks[(size_t)src];
            ++to;
        }
        if (!g->marks.empty()) g->marks.resize(to);
    }
    g->words.resize((size_t)g->built->num_long * pw);
    g->marks.insert(g->marks.end(), new_marks.begin(), new_marks.end());
    auto is_true = [&](int32_t l) {
        return (((uint32_t)g->bits[(size_t)(l >> 5)] >> (l & 31)) & 1u) != 0;
    };
    /* A word is the count and the sum of the literals not yet false, as the kernels keep it: each
     * falsified literal takes 1 + (its index << shift) off its clause's word. */
    int32_t long_id = kept_long;
    const int32_t *lit = flat.data() + kept_lits;
    for (int32_t c = 0; c < add->num_clauses; ++c) {
        const int32_t k = add->clause_sizes[(size_t)c];
        uint32_t count = 0, sum = 0;
        bool satisfied = false;
        int32_t open = -1;
        for (int32_t i = 0; i < k; ++i) {
            const int32_t l = (int32_t)lit_index_from_dimacs(lit[i], old.num_vars);
            if (is_true(l)) satisfied = true;
            if (!is_true(l ^ 1)) {
                ++count;
                sum += (uint32_t)l;
                open = l;
            }
        }
        if (is_long_clause(k))
            packed_put(g->words.data() + (size_t)long_id++ * pw, old.shift, count, sum);
        if (!satisfied) {
            if (count == 0) g->conflict = true;
            else if (count == 1) g->forced.push_back(open);
        }
        lit += k;
    }
    if (g->built->has_empty_clause) g->conflict = true;
    return GPAP_OK;
}

gpap_status gpap::formula_change_upload(const FormulaState &old, FormulaChange *g) {
    std::shared_ptr<FormulaState> F;
    GPAP_TRY(formula_state_upload(old.dev, g->built.get(), old.shift, /*with_init=*/false, &F));
    if (!g->words.empty())
        GPAP_TRY(put(*F, F->packed_flushed, g->words.data(), g->words.size() * sizeof(int32_t)));
    GPAP_TRY(put(*F, F->abits_flushed, g->bits.data(), g->bits.size() * sizeof(int32_t)));
    if (!g->marks.empty())
        GPAP_TRY(put(*F, F->clause_marks, g->marks.data(), g->marks.size() * sizeof(int32_t)));
    F->flush_conflict = (old.flush_conflict || g->conflict) ? 1 : 0;
    F->flush_ready = 1;
    F->host = std::move(g->built);
    F->clause_ids = std::move(g->clause_ids);
    F->next_clause_id = g->next_clause_id;
    g->state = std::move(F);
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
