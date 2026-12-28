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
 * there. Two exceptions: the per-clause arrays are copied when they outgrow their room (at the
 * first change that adds, then by an eighth at a time), and the literals of a long clause that
 * the engine was created with are read off that formula's lists, a pass over them for each change
 * that removes such a clause. */
class HostClauses {
  public:
    /* The clauses of `f`, which the caller may free: its lists are copied. Throws bad_alloc. */
    explicit HostClauses(const gpap_formula &f);
    ~HostClauses();
    HostClauses(const HostClauses &) = delete;
    HostClauses &operator=(const HostClauses &) = delete;

    int32_t count() const { return (int32_t)sizes_.size(); }
    int32_t num_long() const { return base_long_ + (int32_t)added_.size(); }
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
    /* The literals (indices) of the long clauses at `places`, ascending, one clause after
     * another; `lens` are their lengths. */
    std::vector<int32_t> long_literals(const std::vector<int32_t> &places,
                                       const std::vector<int32_t> &lens) const;
    /* Every clause, by position, as gpap_formula_from_clauses takes them. */
    void write_out(std::vector<int32_t> *flat, std::vector<int32_t> *lens) const;
    /* The lists of the formula the engine was created on while no clause has come or gone, else
     * NULL: the device then holds the only copy. */
    const gpap_formula *lists() const { return changed_ ? nullptr : base_.get(); }

    /* Take the room `apply` will need, so that it cannot fail; nothing else changes. */
    void make_room(const FormulaChange &g);
    void apply(const FormulaChange &g) noexcept;

  private:
    int32_t base_slot(int32_t place) const {
        return base_slots_.empty() ? place : base_slots_[(size_t)place];
    }

    std::vector<int32_t> sizes_, places_;     /* by position */
    std::vector<int32_t> bins_, units_;       /* by place: two literals a pair, one a unit */
    int64_t total_lits_ = 0;
    /* A position below ids_from_ is its clause's id; ids_ holds the others. No clause removed
     * yet: every one. */
    int64_t next_id_ = 0;
    int32_t ids_from_ = INT32_MAX;
    std::vector<int64_t> ids_;

    /* The formula the engine was created on: its lists alone, and NULL once a change has left none
     * of its long clauses. base_long_ of those are left, and they hold the first places;
     * base_slots_ has their numbers in those lists, empty while none was removed, when a place is
     * the number. */
    std::unique_ptr<const gpap_formula> base_;
    int32_t base_long_ = 0;
    std::vector<int32_t> base_slots_;
    /* The long clauses added since, in the places after those: where each one's literals start in
     * added_lits_, and how many. A removed one's stay there until make_room drops them. */
    struct Added {
        int64_t at;
        int32_t len;
    };
    std::vector<Added> added_;
    std::vector<int32_t> added_lits_;
    int64_t added_live_ = 0;                  /* literals of added_lits_ still in use */
    bool changed_ = false;
};

}  // namespace gpap

#endif /* GPAP_HOST_CLAUSES_HPP */
