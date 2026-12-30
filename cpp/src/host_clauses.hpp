/* The clauses of a live engine's formula, on the host: the ids that name them, where a readout
 * finds each one's state on the device, and the literals a change of the formula needs. One per
 * engine, held by its FormulaState (gpap_internal.hpp), and carried from the old state to the new
 * one when the clauses change (change_formula, engine.cpp), after the device has the new formula:
 * so a change that fails leaves it as it was. */
#ifndef GPAP_HOST_CLAUSES_HPP
#define GPAP_HOST_CLAUSES_HPP

#include <climits>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "gpap/gpap.h"

struct gpap_formula;

namespace gpap {

struct FormulaChange;

/* A CLAUSE has a POSITION, its rank among the clauses the engine has now, by id, which is its
 * column in every per-clause readout; and a PLACE, its rank among those of its kind (one literal,
 * two, three or more), which is where the device keeps it: a long clause's packed word and its
 * number in the occurrence lists, a binary clause's pair, and a unit's, after every pair.
 *
 * What a change costs here is the change and the clauses from the first removed one on, not the
 * formula: clauses are added at the end, and a caller that removes what it added removes from
 * there. Two exceptions, neither at every change: the arrays are copied when they outgrow their
 * room (at the first change that adds, then by an eighth at a time) and the literals when removed
 * clauses hold most of theirs; and the first change that removes a long clause the engine was
 * created with writes out the literals of all of those, in one pass over that formula's lists. */
class HostClauses {
  public:
    /* The clauses of `f`, which the caller may free: its lists are copied. Throws bad_alloc. */
    explicit HostClauses(const gpap_formula &f);
    ~HostClauses();
    HostClauses(const HostClauses &) = delete;
    HostClauses &operator=(const HostClauses &) = delete;

    int32_t count() const { return (int32_t)sizes_.size(); }
    int32_t num_long() const { return base_long_ + (int32_t)own_.size(); }
    int32_t num_bin() const { return (int32_t)(bins_.size() / 2); }
    int32_t num_units() const { return (int32_t)units_.size(); }
    int64_t total_lits() const { return total_lits_; }
    /* Entries of the occurrence lists: one for each literal of a clause of two or more. */
    int64_t entries() const { return total_lits_ - num_units(); }

    int32_t size(int32_t c) const { return sizes_[(size_t)c]; }
    int32_t place(int32_t c) const { return places_[(size_t)c]; }
    /* The two literals (indices, the smaller first) of the binary clause at place b, and the
     * literal of the unit at place u. */
    const int32_t *pair(int32_t b) const { return &bins_[2 * (size_t)b]; }
    int32_t unit(int32_t u) const { return units_[(size_t)u]; }

    /* Ids ascend with the position and are never given twice. */
    int64_t next_id() const { return next_id_; }
    int64_t id(int32_t c) const { return c < ids_from_ ? c : ids_[(size_t)(c - ids_from_)]; }
    int32_t at(int64_t id) const;             /* its position, or -1: never given, or removed */
    int32_t first_from(int64_t id) const;     /* the first position whose clause has this id or a
                                                 later one; count() where none has */

    /* Whether the `n` literals (DIMACS) are clause c's, each once, in any order. */
    bool is(int32_t c, const int32_t *lits, int64_t n, int32_t num_vars) const;
    /* The literals (indices) of the long clauses at `places`, one clause after another: those a
     * change removes, once make_room has seen it. */
    std::vector<int32_t> long_literals(const std::vector<int32_t> &places) const;
    /* Every clause, by position, as gpap_formula_from_clauses takes them. */
    void write_out(std::vector<int32_t> *flat, std::vector<int32_t> *lens) const;
    /* The lists of the formula the engine was created on while no clause has come or gone, else
     * NULL: the device then holds the only copy. NULL also after a failed change that would have
     * removed one of its long clauses (own_base). */
    const gpap_formula *lists() const { return changed_ ? nullptr : base_.get(); }

    /* Take the room `apply` will need, so that it cannot fail; the clauses stay as they are. */
    void make_room(const FormulaChange &g);
    void apply(const FormulaChange &g) noexcept;

  private:
    /* The lengths and the literals of the long clauses still in base_, by place. */
    void base_literals(std::vector<int32_t> *lens, std::vector<int32_t> *lits) const;
    /* Move those clauses from base_ to own_, with room for `more` clauses of `more_lits` literals,
     * and let base_ go. On bad_alloc nothing has changed. */
    void own_base(size_t more, size_t more_lits);

    std::vector<int32_t> sizes_, places_;     /* by position */
    std::vector<int32_t> bins_, units_;       /* by place: two literals a pair, one a unit */
    int64_t total_lits_ = 0;
    /* A position below ids_from_ is its clause's id; ids_ holds the others. No clause removed
     * yet: every one. */
    int64_t next_id_ = 0;
    int32_t ids_from_ = INT32_MAX;
    std::vector<int64_t> ids_;

    /* The long clauses the engine was created with, as long as none of them was removed: that
     * formula's lists alone, where a clause's number is its place, and how many there are, in the
     * first places. The first removal moves them to own_ (own_base), so a caller that never
     * removes one holds their literals once, and one that does pays the pass over the lists
     * once. NULL and 0 from then on. */
    std::unique_ptr<const gpap_formula> base_;
    int32_t base_long_ = 0;
    /* The long clauses in the places after those: where each one's literals start in own_lits_,
     * and how many. A removed one's stay there until make_room drops them. */
    struct Long {
        int64_t at;
        int32_t len;
    };
    std::vector<Long> own_;
    std::vector<int32_t> own_lits_;
    int64_t own_live_ = 0;                    /* literals of own_lits_ still in use */
    bool changed_ = false;
};

}  // namespace gpap

#endif /* GPAP_HOST_CLAUSES_HPP */
