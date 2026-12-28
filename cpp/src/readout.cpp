/* Row selections and readout: the completion test, the soundness check and the two gathers the
 * sampler needs, all on device — the host receives a count or a small matrix, never (K, M). */
#include "gpap_internal.hpp"

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

using gpap::buf;
using gpap::DevBuf;
using gpap::i32;
using gpap::set_error;

namespace gpap {
gpap_status engine_use_ctx(gpap_engine *e);
gpap_status engine_stage(gpap_engine *e, DevBuf &dst, const void *host, size_t n);
gpap_status engine_ensure_rows(gpap_engine *e, int32_t slot);
size_t engine_readout_slice_bytes();
int64_t readout_floor_rows(int64_t per_row);
}  // namespace gpap

using gpap::engine_ensure_rows;
using gpap::engine_readout_slice_bytes;
using gpap::engine_stage;
using gpap::engine_use_ctx;

namespace {

/* Rows one readout slice takes, for `per_row` bytes a row: the slice's bytes, or what the bound
 * in force leaves where that is less (a memory limit, a host's grant, the default budget;
 * staging_b's own bytes count back: a grow frees it first). Never under readout_floor_rows (32,
 * or for rows too wide for 32 in a slice what fits in whole fours, at least four), in whole
 * thirty-twos from 32 and whole fours below: a slice starts at a multiple of its rows, so its
 * row-pointer offset (4 bytes a row) stays 16-byte aligned. Every bound sets the widest
 * readout's floor aside when it sizes the batch (engine.cpp, exact_terms, readout_reserve): a
 * fixed 32 rows of 2N there took 64 bytes a variable, more than a large formula's rows.
 *
 * A slice is one buffer. On a device that limits one, the row state may span pieces, so the
 * floor's rows of a readout can pass the limit: there the slice is what one buffer holds, in
 * whole sixteens of rows, which keep the offset aligned too, wherever sixteen fit. Fewer fit
 * only where a row is a sixteenth of the limit, on a plug that passes an offset argument as a
 * copy (OpenCL's `view`), which needs no alignment. */
int32_t slice_rows(gpap_engine *e, int64_t per_row) {
    const int64_t bytes = std::min<int64_t>(
        (int64_t)engine_readout_slice_bytes(),
        gpap::engine_transient_room(e, (int64_t)e->staging_b.bytes));
    int64_t step = std::max<int64_t>(gpap::readout_floor_rows(per_row),
                                     bytes / std::max<int64_t>(per_row, 1));
    step = std::min<int64_t>(step, INT32_MAX);
    step = step >= 32 ? step / 32 * 32 : step / 4 * 4;
    const int64_t whole = e->dev->rows_in_one_buffer(per_row);
    if (step > whole) step = whole >= 16 ? whole / 16 * 16 : std::max<int64_t>(whole, 1);
    return step > 0 ? (int32_t)step : 32;
}

/* Reduce an (n,) int8 flag array into e->scratch_i32[0] and read it back (one sync). */
gpap_status reduce_flags(gpap_engine *e, DevBuf &flags, int32_t n, int32_t *out) {
    GPAP_TRY(e->gpu->run("sum_i8_to", 1, 1, {buf(flags), i32(n), buf(e->scratch_i32)}));
    return e->gpu->download(out, e->scratch_i32.ptr, 0, sizeof(int32_t));
}

}  // namespace

extern "C" gpap_status gpap_pair_mask_create(gpap_engine *e, const int32_t *vars, int32_t n_vars,
                                             int32_t *mask_id_out) {
    if (!e || !mask_id_out) return GPAP_ERR_ARG;
    GPAP_TRY(engine_use_ctx(e));
    /* Even bit 2v per selected variable; padding pairs beyond N stay 0, so the mask is needed. */
    std::vector<uint32_t> bits((size_t)e->fs->nw, 0u);
    const int32_t n = vars ? n_vars : e->fs->num_vars;
    for (int32_t i = 0; i < n; ++i) {
        const int32_t v = vars ? vars[i] : i;
        if (v < 0 || v >= e->fs->num_vars) {
            set_error("pair mask: variable %d out of range (N=%d)", v, e->fs->num_vars);
            return GPAP_ERR_ARG;
        }
        bits[(size_t)(v >> 4)] |= 1u << (2 * (v & 15));
    }
    gpap::FormulaBuf *mask = new gpap::FormulaBuf();
    gpap_status st = engine_stage(e, *mask, bits.data(), bits.size() * sizeof(uint32_t));
    if (st != GPAP_OK) {
        delete mask;
        return st;
    }
    e->pair_masks.push_back(mask);
    *mask_id_out = (int32_t)e->pair_masks.size() - 1;
    return GPAP_OK;
}

extern "C" gpap_status gpap_select_complete(gpap_engine *e, int32_t mask_id, int32_t slot,
                                            int32_t *count_out) {
    if (!e || slot < 0 || slot >= GPAP_SLOTS || mask_id < 0 || mask_id >= (int32_t)e->pair_masks.size())
        return GPAP_ERR_ARG;
    GPAP_TRY(engine_use_ctx(e));
    Selection &s = e->slots[slot];
    GPAP_TRY(s.mask.reserve(e->mem, (size_t)e->K));

    GPAP_TRY(e->gpu->run("complete_mask", e->K, 1,
                         {buf(e->abits), buf(*e->pair_masks[(size_t)mask_id]), buf(e->active),
                          buf(s.mask), i32(e->fs->nw)}));
    s.rows_valid = false;
    s.selected = true;
    GPAP_TRY(reduce_flags(e, s.mask, e->K, &s.count));
    if (count_out) *count_out = s.count;
    return GPAP_OK;
}

extern "C" gpap_status gpap_selection_set(gpap_engine *e, int32_t slot, const int32_t *rows,
                                          int32_t n_rows) {
    if (!e || slot < 0 || slot >= GPAP_SLOTS || n_rows < 0 || (n_rows && !rows))
        return GPAP_ERR_ARG;
    GPAP_TRY(engine_use_ctx(e));
    Selection &s = e->slots[slot];
    for (int32_t i = 0; i < n_rows; ++i)
        if (rows[i] < 0 || rows[i] >= e->K) {
            set_error("selection row %d out of range (K=%d)", rows[i], e->K);
            return GPAP_ERR_ARG;
        }
    s.host_rows.assign(rows, rows + n_rows);
    s.count = n_rows;
    /* Invalidated BEFORE the fallible upload: the host side has already moved, so a failed one
     * would pair the NEW count with the OLD device rows, with no error downstream. */
    s.rows_valid = false;
    s.selected = true;
    GPAP_TRY(engine_stage(e, s.rows, s.host_rows.data(),
                          s.host_rows.size() * sizeof(int32_t)));
    s.rows_valid = true;
    return GPAP_OK;
}

extern "C" gpap_status gpap_selection_rows(gpap_engine *e, int32_t slot, int32_t *rows_out,
                                           int32_t capacity) {
    if (!e || slot < 0 || slot >= GPAP_SLOTS || !rows_out || capacity < 0) return GPAP_ERR_ARG;
    GPAP_TRY(engine_use_ctx(e));
    GPAP_TRY(engine_ensure_rows(e, slot));
    const Selection &s = e->slots[slot];
    /* Bounded by the caller's capacity: the selection can be recompacted since the count. */
    const size_t n = std::min((size_t)capacity, s.host_rows.size());
    if (n) memcpy(rows_out, s.host_rows.data(), n * sizeof(int32_t));
    return GPAP_OK;
}

extern "C" gpap_status gpap_check_sound(gpap_engine *e, int32_t slot, int32_t max_rows,
                                        int32_t *n_unsound_out) {
    if (!e || slot < 0 || slot >= GPAP_SLOTS || !n_unsound_out) return GPAP_ERR_ARG;
    GPAP_TRY(gpap::engine_reject_if_packed_is_baseline(e, "gpap_check_sound"));
    GPAP_TRY(engine_use_ctx(e));
    GPAP_TRY(engine_ensure_rows(e, slot));
    Selection &s = e->slots[slot];
    int32_t n = s.count;
    if (max_rows > 0 && max_rows < n) n = max_rows;
    *n_unsound_out = 0;
    if (n == 0) return GPAP_OK;

    GPAP_TRY(e->staging_b.reserve(e->mem, (size_t)n));
    /* Long clauses against their packed words, binary/unit against the bitmap via the
     * (n_pairs, 2) pair list (helpers.py::sound_rows). */
    const std::string key = std::string("sound_rows.") + e->fs->tag();
    GPAP_TRY(e->gpu->run(key.c_str(), n, 1,
                         {buf(e->packed), buf(e->abits), buf(s.rows), i32(e->fs->num_long), i32(e->fs->nw),
                          buf(e->fs->pair_check), i32(e->fs->n_pairs), buf(e->staging_b),
                          i32(e->fs->shift)}));
    return reduce_flags(e, e->staging_b, n, n_unsound_out);
}

extern "C" gpap_status gpap_var_bits(gpap_engine *e, int32_t slot, const int32_t *cols,
                                     int32_t n_cols, int8_t *out_host, int32_t max_rows) {
    if (!e || slot < 0 || slot >= GPAP_SLOTS || n_cols < 0 || max_rows < 0 ||
        (n_cols > 0 && (!cols || !out_host)))
        return GPAP_ERR_ARG;
    GPAP_TRY(engine_use_ctx(e));
    GPAP_TRY(engine_ensure_rows(e, slot));
    Selection &s = e->slots[slot];
    const int32_t n_rows = std::min(max_rows, s.count);
    /* Zero rows or columns are legal: a fully determined formula has nothing to gather. */
    if (n_rows == 0 || n_cols == 0) return GPAP_OK;

    GPAP_TRY(engine_stage(e, e->staging_a, cols, (size_t)n_cols * sizeof(int32_t)));
    /* Slice the rows so the (rows, n_cols) transient stays bounded. */
    const int32_t step = slice_rows(e, n_cols);
    GPAP_TRY(e->staging_b.reserve(e->mem, (size_t)std::min(step, n_rows) * (size_t)n_cols));

    for (int32_t r0 = 0; r0 < n_rows; r0 += step) {
        const int32_t rows = std::min(step, n_rows - r0);
        /* this slice's rows: an input view into the selection's row list */
        GPAP_TRY(e->gpu->run("var_bits", rows, n_cols,
                             {buf(e->abits), buf(s.rows, (size_t)r0 * sizeof(int32_t)),
                              buf(e->staging_a), buf(e->staging_b), i32(n_cols), i32(e->fs->nw)}));
        GPAP_TRY(e->gpu->download(out_host + (size_t)r0 * n_cols, e->staging_b.ptr, 0,
                                  (size_t)rows * n_cols));
    }
    return GPAP_OK;
}

extern "C" gpap_status gpap_assignment_rows(gpap_engine *e, int32_t slot, int8_t *out_host,
                                            int32_t max_rows) {
    if (!e || slot < 0 || slot >= GPAP_SLOTS || max_rows < 0) return GPAP_ERR_ARG;
    GPAP_TRY(engine_use_ctx(e));
    GPAP_TRY(engine_ensure_rows(e, slot));
    Selection &s = e->slots[slot];
    const int32_t two_n = 2 * e->fs->num_vars;
    const int32_t n_rows = std::min(max_rows, s.count);
    if (n_rows == 0 || two_n == 0) return GPAP_OK;
    if (!out_host) return GPAP_ERR_ARG;
    const int32_t step = slice_rows(e, two_n);
    /* One buffer, under the device's one-buffer limit: slice_rows cuts the slice to it (the row
     * state may span pieces, so the batch alone does not). */
    GPAP_TRY(e->staging_b.reserve(e->mem, (size_t)std::min(step, n_rows) * (size_t)two_n));

    for (int32_t r0 = 0; r0 < n_rows; r0 += step) {
        const int32_t rows = std::min(step, n_rows - r0);
        GPAP_TRY(e->gpu->run("unpack_rows", rows, two_n,
                             {buf(e->abits), buf(s.rows, (size_t)r0 * sizeof(int32_t)),
                              buf(e->staging_b), i32(two_n), i32(e->fs->nw)}));
        GPAP_TRY(e->gpu->download(out_host + (size_t)r0 * two_n, e->staging_b.ptr, 0,
                                  (size_t)rows * two_n));
    }
    return GPAP_OK;
}

extern "C" gpap_status gpap_flags(gpap_engine *e, int8_t *active_out, int8_t *conflict_out,
                                  int32_t capacity) {
    if (!e) return GPAP_ERR_ARG;
    if ((active_out || conflict_out) && capacity < e->K) {
        set_error("gpap_flags: buffers hold %d rows, the engine has K=%d", capacity, e->K);
        return GPAP_ERR_ARG;
    }
    GPAP_TRY(engine_use_ctx(e));
    if (active_out) GPAP_TRY(e->gpu->download(active_out, e->active.ptr, 0, (size_t)e->K));
    if (conflict_out) GPAP_TRY(e->gpu->download(conflict_out, e->conflict.ptr, 0, (size_t)e->K));
    return GPAP_OK;
}

extern "C" gpap_status gpap_num_propagated(gpap_engine *e, int32_t *out_host,
                                           int32_t capacity) {
    if (!e || !out_host) return GPAP_ERR_ARG;
    if (capacity < e->K) {
        set_error("gpap_num_propagated: out holds %d rows, the engine has K=%d", capacity, e->K);
        return GPAP_ERR_ARG;
    }
    GPAP_TRY(engine_use_ctx(e));
    std::vector<int32_t> decs((size_t)e->K);
    GPAP_TRY(e->gpu->download(out_host, e->nprops.ptr, 0, (size_t)e->K * sizeof(int32_t)));
    GPAP_TRY(e->gpu->download(decs.data(), e->ndecs.ptr, 0, (size_t)e->K * sizeof(int32_t)));
    for (int32_t i = 0; i < e->K; ++i) out_host[i] -= decs[(size_t)i];   /* implications */
    return GPAP_OK;
}

extern "C" gpap_status gpap_sat_rows(gpap_engine *e, const int32_t *rows, int32_t n_rows,
                                     int32_t *out_host) {
    /* (n, M_TOTAL) in the order of gpap_engine_clause_ids. Long clauses read their packed word's
     * count field; binary and unit clauses have none, so theirs is synthesized from the
     * bitmap. */
    if (!e || !rows || !out_host || n_rows < 0) return GPAP_ERR_ARG;
    GPAP_TRY(gpap::engine_reject_if_packed_is_baseline(e, "gpap_sat_rows"));
    GPAP_TRY(engine_use_ctx(e));
    const gpap::HostClauses &has = *e->fs->clauses;
    const int32_t M = e->fs->num_clauses, ML = e->fs->num_long;
    const size_t pw = (size_t)e->fs->pw();                 /* int32 per packed word */
    /* The bitmap is only read to synthesize binary/unit counts, and that copy is per ROW, so an
     * all-long formula must not pay for it. */
    const bool need_bits = e->fs->n_pairs > 0;
    std::vector<int32_t> lw((size_t)ML * pw);
    std::vector<uint32_t> aw((size_t)(need_bits ? e->fs->nw : 0));
    for (int32_t i = 0; i < n_rows; ++i) {
        if (rows[i] < 0 || rows[i] >= e->K) return GPAP_ERR_ARG;
        if (ML)
            GPAP_TRY(e->gpu->download(lw.data(), e->packed.ptr,
                                      (size_t)rows[i] * ML * pw * sizeof(int32_t),
                                      (size_t)ML * pw * sizeof(int32_t)));
        if (need_bits)
            GPAP_TRY(e->gpu->download(aw.data(), e->abits.ptr,
                                      (size_t)rows[i] * e->fs->nw * sizeof(int32_t),
                                      (size_t)e->fs->nw * sizeof(int32_t)));
        auto not_falsified = [&](int32_t li) -> int32_t {
            const int32_t neg = li ^ 1;
            return (int32_t)(1u - ((aw[(size_t)(neg >> 5)] >> (neg & 31)) & 1u));
        };
        int32_t *dst = out_host + (size_t)i * M;
        for (int32_t c = 0; c < M; ++c) {
            const int32_t n = has.size(c), p = has.place(c);
            dst[c] = gpap::is_long_clause(n)
                         ? (int32_t)gpap::packed_count(lw.data() + (size_t)p * pw, e->fs->shift)
                     : n == 2 ? not_falsified(has.pair(p)[0]) + not_falsified(has.pair(p)[1])
                              : not_falsified(has.unit(p));
        }
    }
    return GPAP_OK;
}

extern "C" gpap_status gpap_packed_rows(gpap_engine *e, const int32_t *rows, int32_t n_rows,
                                        int64_t *out_host) {
    if (!e || !rows || !out_host || n_rows < 0) return GPAP_ERR_ARG;
    GPAP_TRY(engine_use_ctx(e));
    const int32_t M = e->fs->num_long;
    const size_t pw = (size_t)e->fs->pw();                 /* int32 per packed word */
    std::vector<int32_t> row((size_t)M * pw);
    for (int32_t i = 0; i < n_rows; ++i) {
        if (rows[i] < 0 || rows[i] >= e->K) return GPAP_ERR_ARG;
        if (!M) continue;
        GPAP_TRY(e->gpu->download(row.data(), e->packed.ptr,
                                  (size_t)rows[i] * M * pw * sizeof(int32_t),
                                  (size_t)M * pw * sizeof(int32_t)));
        for (int32_t c = 0; c < M; ++c)
            out_host[(size_t)i * M + c] = gpap::packed_get(row.data() + (size_t)c * pw, e->fs->shift);
    }
    return GPAP_OK;
}

extern "C" gpap_status gpap_engine_flushed_assignment(gpap_engine *e, int8_t *out_host) {
    if (!e || !out_host) return GPAP_ERR_ARG;
    GPAP_TRY(engine_use_ctx(e));
    std::vector<uint32_t> words((size_t)e->fs->nw);
    GPAP_TRY(e->gpu->download(words.data(), e->fs->abits_flushed.ptr, 0,
                              (size_t)e->fs->nw * sizeof(uint32_t)));
    const int32_t two_n = 2 * e->fs->num_vars;
    for (int32_t l = 0; l < two_n; ++l)
        out_host[l] = (int8_t)((words[(size_t)(l >> 5)] >> (l & 31)) & 1u);
    return GPAP_OK;
}

/* The marks of the clauses from position `first` on: the long ones among them hold the last
 * words, so only those marks are read. */
static gpap_status read_marks(gpap_engine *e, int32_t first, int32_t *marks_out) {
    const gpap::HostClauses &has = *e->fs->clauses;
    int32_t c = first;
    while (c < has.count() && !gpap::is_long_clause(has.size(c))) marks_out[c++ - first] = GPAP_MARK_NONE;
    if (c == has.count()) return GPAP_OK;
    const int32_t at = has.place(c);
    std::vector<int32_t> marks((size_t)(e->fs->num_long - at), 0);
    if (e->fs->clause_marks.ptr) {
        GPAP_TRY(engine_use_ctx(e));
        GPAP_TRY(e->gpu->download(marks.data(), e->fs->clause_marks.ptr,
                                  (size_t)at * sizeof(int32_t), marks.size() * sizeof(int32_t)));
    }
    for (; c < has.count(); ++c)
        marks_out[c - first] = gpap::is_long_clause(has.size(c)) ? marks[(size_t)(has.place(c) - at)]
                                                                 : GPAP_MARK_NONE;
    return GPAP_OK;
}

extern "C" gpap_status gpap_engine_clause_marks(gpap_engine *e, int32_t *marks_out) {
    if (!e || !marks_out) {
        set_error("gpap_engine_clause_marks: %s must not be NULL", !e ? "engine" : "marks_out");
        return GPAP_ERR_ARG;
    }
    return gpap::guard_entry("gpap_engine_clause_marks",
                             [&] { return read_marks(e, 0, marks_out); });
}

extern "C" gpap_status gpap_engine_clauses_from(gpap_engine *e, int64_t from, int64_t *ids_out,
                                                int32_t *marks_out, int32_t *n_out) {
    if (!e || from < 0) {
        set_error("gpap_engine_clauses_from: %s", !e ? "engine must not be NULL"
                                                     : "an id is never negative");
        return GPAP_ERR_ARG;
    }
    const gpap::HostClauses &has = *e->fs->clauses;
    const int32_t first = has.first_from(from);
    if (n_out) *n_out = has.count() - first;
    if (ids_out)
        for (int32_t c = first; c < has.count(); ++c) ids_out[c - first] = has.id(c);
    if (!marks_out) return GPAP_OK;
    return gpap::guard_entry("gpap_engine_clauses_from",
                             [&] { return read_marks(e, first, marks_out); });
}
