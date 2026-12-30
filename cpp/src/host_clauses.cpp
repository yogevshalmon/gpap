/* The host's record of a live engine's clauses (host_clauses.hpp). */
#include "host_clauses.hpp"

#include <algorithm>
#include <utility>

#include "gpap_internal.hpp"

namespace gpap {
namespace {

/* Room for `n` items. By an eighth at least, so that a run of small additions does not move the
 * array each time. */
template <typename T>
void grow(std::vector<T> &v, size_t n) {
    if (v.capacity() < n) v.reserve(std::max(n, v.capacity() + v.capacity() / 8));
}

/* Take the items `gone` (ascending) out of `v`, whose item i is `unit` neighbours from unit * (i -
 * from) on. */
template <typename T>
void take_out(std::vector<T> &v, const std::vector<int32_t> &gone, int32_t from = 0,
              size_t unit = 1) {
    if (gone.empty()) return;
    auto to = v.begin() + (ptrdiff_t)((size_t)(gone.front() - from) * unit);
    for (size_t i = 0; i < gone.size(); ++i) {
        const auto a = v.begin() + (ptrdiff_t)((size_t)(gone[i] - from + 1) * unit);
        const auto b = i + 1 < gone.size()
                           ? v.begin() + (ptrdiff_t)((size_t)(gone[i + 1] - from) * unit)
                           : v.end();
        to = std::move(a, b, to);
    }
    v.erase(to, v.end());
}

}  // namespace

HostClauses::HostClauses(const gpap_formula &f)
    : sizes_(f.clause_sizes), bins_(f.bin_pairs), units_(f.unit_lits), total_lits_(f.total_lits),
      next_id_(f.num_clauses), base_long_(f.num_long) {
    places_.resize(sizes_.size());
    int32_t l = 0, b = 0, u = 0;
    for (size_t c = 0; c < sizes_.size(); ++c)
        places_[c] = is_long_clause(sizes_[c]) ? l++ : sizes_[c] == 2 ? b++ : u++;
    std::unique_ptr<gpap_formula> lists(new gpap_formula());
    lists->num_vars = f.num_vars;
    lists->num_long = f.num_long;
    lists->occ_offsets = f.occ_offsets;
    lists->occ_mid = f.occ_mid;
    lists->occ_clauses = f.occ_clauses;
    base_ = std::move(lists);
}

HostClauses::~HostClauses() = default;

int32_t HostClauses::first_from(int64_t id) const {
    if (id >= next_id_) return count();        /* ids_from_ may stand past every id: no list yet */
    if (id < ids_from_) return (int32_t)std::max<int64_t>(id, 0);
    return ids_from_ + (int32_t)(std::lower_bound(ids_.begin(), ids_.end(), id) - ids_.begin());
}

int32_t HostClauses::at(int64_t id) const {
    if (id < 0 || id >= next_id_) return -1;
    const int32_t c = first_from(id);
    return c < count() && this->id(c) == id ? c : -1;
}

bool HostClauses::is(int32_t c, const int32_t *lits, int64_t n, int32_t num_vars) const {
    if (n != size(c)) return false;
    std::vector<int32_t> given((size_t)n);
    for (int64_t i = 0; i < n; ++i)
        given[(size_t)i] = (int32_t)lit_index_from_dimacs(lits[i], num_vars);
    std::sort(given.begin(), given.end());
    if (std::adjacent_find(given.begin(), given.end()) != given.end()) return false;
    const int32_t p = place(c);
    if (n == 1) return given[0] == unit(p);
    if (n == 2) return given[0] == pair(p)[0] && given[1] == pair(p)[1];
    if (p >= base_long_) {
        const Long &a = own_[(size_t)(p - base_long_)];
        std::vector<int32_t> own(own_lits_.begin() + a.at, own_lits_.begin() + a.at + a.len);
        std::sort(own.begin(), own.end());
        return own == given;
    }
    /* As many distinct literals as the clause has, each one of its own: the long part of the list
     * a literal's negation walks holds the clauses the literal is in, ascending. */
    for (const int32_t l : given) {
        const auto list = base_->occ_clauses.begin();
        if (!std::binary_search(list + base_->occ_mid[(size_t)(l ^ 1)],
                                list + base_->occ_offsets[(size_t)(l ^ 1) + 1], p))
            return false;
    }
    return true;
}

std::vector<int32_t> HostClauses::long_literals(const std::vector<int32_t> &places) const {
    std::vector<int32_t> lits;
    for (const int32_t p : places) {
        const Long &c = own_[(size_t)(p - base_long_)];
        lits.insert(lits.end(), own_lits_.begin() + c.at, own_lits_.begin() + c.at + c.len);
    }
    return lits;
}

/* One pass over the lists, each entry's literal to its clause's next free place. The lists name the
 * clauses in no order that memory likes, so the entries wait in a buffer for every kNear clauses,
 * whose literals lie together, and a full buffer is written at once: several times as fast on a
 * large formula. A list's order is kept. */
void HostClauses::base_literals(std::vector<int32_t> *lens, std::vector<int32_t> *lits) const {
    lens->reserve((size_t)base_long_);
    for (size_t c = 0; lens->size() < (size_t)base_long_; ++c)
        if (is_long_clause(sizes_[c])) lens->push_back(sizes_[c]);
    std::vector<int32_t> to(lens->size() + 1, 0);          /* literals fit an int32 (the builder) */
    for (size_t p = 0; p < lens->size(); ++p) to[p + 1] = to[p] + (*lens)[p];
    lits->resize((size_t)to.back());
    if (lens->empty()) return;
    constexpr size_t kNear = 1 << 12, kFull = 1 << 11;
    struct Entry {
        int32_t clause, lit;
    };
    const size_t n = (lens->size() - 1) / kNear + 1;
    std::vector<Entry> wait(n * kFull);
    std::vector<size_t> waiting(n, 0);
    const auto write = [&](size_t b) {
        const Entry *const e = &wait[b * kFull];
        for (size_t i = 0; i < waiting[b]; ++i)
            (*lits)[(size_t)to[(size_t)e[i].clause]++] = e[i].lit;
        waiting[b] = 0;
    };
    for (int32_t l = 0; l < 2 * base_->num_vars; ++l) {
        const size_t end = (size_t)base_->occ_offsets[(size_t)l + 1];
        for (size_t e = (size_t)base_->occ_mid[(size_t)l]; e < end; ++e) {
            const int32_t c = base_->occ_clauses[e];
            const size_t b = (size_t)c / kNear;
            wait[b * kFull + waiting[b]] = {c, l ^ 1};
            if (++waiting[b] == kFull) write(b);
        }
    }
    for (size_t b = 0; b < n; ++b) write(b);
}

void HostClauses::own_base(size_t more, size_t more_lits) {
    std::vector<int32_t> lens, lits;
    base_literals(&lens, &lits);
    std::vector<Long> own;
    own.reserve((size_t)num_long() + more);
    const int64_t n_lits = (int64_t)lits.size();
    int64_t at = 0;
    for (const int32_t n : lens) {
        own.push_back({at, n});
        at += n;
    }
    for (const Long &c : own_) own.push_back({c.at + n_lits, c.len});
    grow(lits, lits.size() + own_lits_.size() + more_lits);
    lits.insert(lits.end(), own_lits_.begin(), own_lits_.end());
    /* Nothing below allocates. */
    own_.swap(own);
    own_lits_.swap(lits);
    own_live_ += n_lits;
    base_long_ = 0;
    base_.reset();
}

void HostClauses::write_out(std::vector<int32_t> *flat, std::vector<int32_t> *lens) const {
    *lens = sizes_;
    std::vector<int32_t> base_lens, lits;
    base_literals(&base_lens, &lits);
    for (const Long &c : own_)
        lits.insert(lits.end(), own_lits_.begin() + c.at, own_lits_.begin() + c.at + c.len);
    flat->clear();
    flat->reserve((size_t)total_lits_);
    const int32_t *next = lits.data();
    for (int32_t c = 0; c < count(); ++c) {
        const int32_t n = size(c);
        const int32_t *from = n == 1 ? &units_[(size_t)place(c)] : n == 2 ? pair(place(c)) : next;
        if (is_long_clause(n)) next += n;
        for (int32_t i = 0; i < n; ++i) flat->push_back(dimacs_from_lit_index(from[i]));
    }
}

void HostClauses::make_room(const FormulaChange &g) {
    const size_t n_add = g.lens.size();
    const int32_t first = g.gone.empty() ? count() : g.gone.front();
    grow(sizes_, sizes_.size() + n_add);
    grow(places_, places_.size() + n_add);
    grow(bins_, bins_.size() + 2 * n_add);
    grow(units_, units_.size() + n_add);
    if (!g.gone.empty() || ids_from_ != INT32_MAX)
        grow(ids_, (size_t)(count() - std::min(first, std::min(ids_from_, count()))) + n_add);
    if (!g.gone_long.empty() && g.gone_long.front() < base_long_) own_base(n_add, g.lits.size());
    grow(own_, own_.size() + n_add);
    /* Drop the literals of clauses removed before once they are the larger part. */
    if ((int64_t)own_lits_.size() > 2 * own_live_ + (1 << 16)) {
        std::vector<int32_t> live;
        live.reserve((size_t)own_live_ + g.lits.size());
        for (Long &a : own_) {
            const int64_t to = (int64_t)live.size();
            live.insert(live.end(), own_lits_.begin() + a.at, own_lits_.begin() + a.at + a.len);
            a.at = to;
        }
        own_lits_.swap(live);
    }
    grow(own_lits_, own_lits_.size() + g.lits.size());
}

/* Nothing here allocates: make_room took the room. */
void HostClauses::apply(const FormulaChange &g) noexcept {
    const int32_t before = count();
    const int32_t first = g.gone.empty() ? before : g.gone.front();
    /* The ids of the clauses from the first removed one on are not their positions any more. */
    if (!g.gone.empty() && first < ids_from_) {
        const int32_t was = std::min(ids_from_, before);
        ids_.insert(ids_.begin(), (size_t)(was - first), 0);
        for (int32_t c = first; c < was; ++c) ids_[(size_t)(c - first)] = c;
        ids_from_ = first;
    }
    take_out(ids_, g.gone, ids_from_);
    if (ids_from_ != INT32_MAX)
        for (size_t i = 0; i < g.lens.size(); ++i) ids_.push_back(next_id_ + (int64_t)i);
    next_id_ += (int64_t)g.lens.size();

    /* The clauses of each kind that stand before the first removed one: they keep their places. */
    int32_t l = num_long(), b = num_bin(), u = num_units();
    for (int32_t c = first; c < before; ++c) {
        const int32_t n = sizes_[(size_t)c];
        --(is_long_clause(n) ? l : n == 2 ? b : u);
    }
    for (const int32_t c : g.gone) total_lits_ -= sizes_[(size_t)c];
    take_out(sizes_, g.gone);
    sizes_.insert(sizes_.end(), g.lens.begin(), g.lens.end());
    places_.resize(sizes_.size());
    for (size_t c = (size_t)first; c < sizes_.size(); ++c) {
        const int32_t n = sizes_[c];
        places_[c] = is_long_clause(n) ? l++ : n == 2 ? b++ : u++;
    }

    take_out(bins_, g.gone_bin, 0, 2);
    take_out(units_, g.gone_unit);
    for (const int32_t p : g.gone_long) own_live_ -= own_[(size_t)(p - base_long_)].len;
    take_out(own_, g.gone_long, base_long_);   /* own_base: none stands before base_long_ */
    if (!base_long_) base_.reset();            /* nothing reads the first formula's lists again */

    const int32_t *lit = g.lits.data();
    for (const int32_t n : g.lens) {
        total_lits_ += n;
        if (n == 1) {
            units_.push_back(lit[0]);
        } else if (n == 2) {
            bins_.push_back(std::min(lit[0], lit[1]));
            bins_.push_back(std::max(lit[0], lit[1]));
        } else {
            own_.push_back({(int64_t)own_lits_.size(), n});
            own_lits_.insert(own_lits_.end(), lit, lit + n);
            own_live_ += n;
        }
        lit += n;
    }
    changed_ = true;
}

}  // namespace gpap
