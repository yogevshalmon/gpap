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
        const Added &a = added_[(size_t)(p - base_long_)];
        std::vector<int32_t> own(added_lits_.begin() + a.at, added_lits_.begin() + a.at + a.len);
        std::sort(own.begin(), own.end());
        return own == given;
    }
    /* As many distinct literals as the clause has, each one of its own: the long part of the list
     * a literal's negation walks holds the clauses the literal is in, ascending. */
    const int32_t slot = base_slot(p);
    for (const int32_t l : given) {
        const auto list = base_->occ_clauses.begin();
        if (!std::binary_search(list + base_->occ_mid[(size_t)(l ^ 1)],
                                list + base_->occ_offsets[(size_t)(l ^ 1) + 1], slot))
            return false;
    }
    return true;
}

std::vector<int32_t> HostClauses::long_literals(const std::vector<int32_t> &places,
                                                const std::vector<int32_t> &lens) const {
    std::vector<int64_t> to(places.size() + 1, 0);             /* where each one's next literal goes */
    for (size_t i = 0; i < places.size(); ++i) to[i + 1] = to[i] + lens[i];
    std::vector<int32_t> lits((size_t)to.back());
    const size_t n_base =
        (size_t)(std::lower_bound(places.begin(), places.end(), base_long_) - places.begin());
    for (size_t i = n_base; i < places.size(); ++i) {
        const auto from = added_lits_.begin() + added_[(size_t)(places[i] - base_long_)].at;
        std::copy(from, from + lens[i], lits.begin() + to[i]);
    }
    if (!n_base) return lits;
    /* The clauses the engine was created with, off its lists: one pass over the part of each that
     * can hold one of them. */
    const int32_t first = base_slot(places[0]), last = base_slot(places[n_base - 1]);
    std::vector<int32_t> which((size_t)(last - first) + 1, -1);    /* number in the lists -> i */
    for (size_t i = 0; i < n_base; ++i) which[(size_t)(base_slot(places[i]) - first)] = (int32_t)i;
    const int32_t *const cls = base_->occ_clauses.data();
    for (int64_t l = 0; l < 2ll * base_->num_vars; ++l) {
        const int32_t *e = cls + base_->occ_mid[(size_t)l];
        const int32_t *const end = cls + base_->occ_offsets[(size_t)l + 1];
        if (first) e = std::lower_bound(e, end, first);
        for (; e != end && *e <= last; ++e) {
            const int32_t i = which[(size_t)(*e - first)];
            if (i >= 0) lits[(size_t)to[(size_t)i]++] = (int32_t)(l ^ 1);
        }
    }
    return lits;
}

void HostClauses::write_out(std::vector<int32_t> *flat, std::vector<int32_t> *lens) const {
    *lens = sizes_;
    std::vector<int32_t> places((size_t)num_long()), long_lens;
    for (size_t p = 0; p < places.size(); ++p) places[p] = (int32_t)p;
    long_lens.reserve(places.size());
    for (const int32_t n : sizes_)
        if (is_long_clause(n)) long_lens.push_back(n);
    const std::vector<int32_t> lits = long_literals(places, long_lens);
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
    if (!g.gone_long.empty() && g.gone_long.front() < base_long_ && base_slots_.empty()) {
        base_slots_.resize((size_t)base_long_);
        for (int32_t p = 0; p < base_long_; ++p) base_slots_[(size_t)p] = p;
    }
    grow(added_, added_.size() + n_add);
    /* Drop the literals of clauses removed before once they are the larger part. */
    if ((int64_t)added_lits_.size() > 2 * added_live_ + (1 << 16)) {
        std::vector<int32_t> live;
        live.reserve((size_t)added_live_ + g.lits.size());
        for (Added &a : added_) {
            const int64_t to = (int64_t)live.size();
            live.insert(live.end(), added_lits_.begin() + a.at, added_lits_.begin() + a.at + a.len);
            a.at = to;
        }
        added_lits_.swap(live);
    }
    grow(added_lits_, added_lits_.size() + g.lits.size());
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
    const auto cut = std::lower_bound(g.gone_long.begin(), g.gone_long.end(), base_long_);
    const int32_t base_gone = (int32_t)(cut - g.gone_long.begin());
    if (base_gone) {
        size_t to = (size_t)g.gone_long.front(), k = 0;
        for (size_t p = to; p < base_slots_.size(); ++p) {
            if (k < (size_t)base_gone && (size_t)g.gone_long[k] == p) ++k;
            else base_slots_[to++] = base_slots_[p];
        }
        base_slots_.resize(to);
    }
    if (cut != g.gone_long.end()) {
        size_t to = (size_t)(*cut - base_long_);
        auto k = cut;
        for (size_t i = to; i < added_.size(); ++i) {
            if (k != g.gone_long.end() && (size_t)(*k - base_long_) == i) {
                added_live_ -= added_[i].len;
                ++k;
            } else {
                added_[to++] = added_[i];
            }
        }
        added_.resize(to);
    }
    base_long_ -= base_gone;
    if (!base_long_) {                         /* nothing reads the first formula's lists again */
        base_.reset();
        std::vector<int32_t>().swap(base_slots_);
    }

    const int32_t *lit = g.lits.data();
    for (const int32_t n : g.lens) {
        total_lits_ += n;
        if (n == 1) {
            units_.push_back(lit[0]);
        } else if (n == 2) {
            bins_.push_back(std::min(lit[0], lit[1]));
            bins_.push_back(std::max(lit[0], lit[1]));
        } else {
            added_.push_back({(int64_t)added_lits_.size(), n});
            added_lits_.insert(added_lits_.end(), lit, lit + n);
            added_live_ += n;
        }
        lit += n;
    }
    changed_ = true;
}

}  // namespace gpap
