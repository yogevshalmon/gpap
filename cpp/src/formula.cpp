/* CNF formula construction: DIMACS parsing, the negated-occurrence CSR, and the packed
 * clause-word initial state. The only implementation; the Python class is a facade over it.
 * Literal indexing (2N): +v -> 2(v-1), -v -> 2(v-1)+1, negation l ^ 1, and occ[l] = the clauses
 * where ~l appears, so setting l TRUE falsifies a literal in exactly those. Clauses are
 * SEGREGATED BY LENGTH (see gpap_internal.hpp): binary entries first in every occ segment with
 * the OTHER LITERAL as payload, then long (>=3) entries with the re-indexed long clause id;
 * units have no occ entry, and each sub-range stays clause-ascending. */
#include "gpap_internal.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using gpap::dimacs_from_lit_index;
using gpap::set_error;

/* DIMACS -> 2N index, or -1 if the literal is 0 or out of range (gpap::lit_index_from_dimacs
 * is the conversion; this only narrows). Do not take the magnitude before the range check. */
static inline int32_t lit_index(int32_t ext, int32_t nv) {
    return (int32_t)gpap::lit_index_from_dimacs(ext, nv);
}

/* Bits of a sum field that holds the value 2N: one value past the largest literal index, the
 * margin the packed word has always kept. Two at least, so a count field never reaches an
 * int32 word's sign bit. */
static int32_t sum_bits(int64_t two_n) {
    int32_t bits = 2;
    while ((1ll << bits) <= two_n) ++bits;
    return bits;
}

gpap_status gpap::packed_shift(int32_t num_vars, int32_t max_clause_len, int32_t pin,
                               int32_t *out) {
    const int64_t two_n = 2ll * num_vars;
    const int32_t sum = sum_bits(two_n);
    const auto holds = [&](int32_t shift) {
        return shift >= 1 && shift <= 30 && sum <= 32 - shift &&
               max_clause_len <= packed_max_len(shift);
    };
    if (pin < 0 || pin > 30) {
        set_error("a packed split of %d was pinned (force_shift, or GPAP_SHIFT): 1..30 is an "
                  "int32 word's count field, 0 the formula's own", pin);
        return GPAP_ERR_ARG;
    }
    const int32_t shift = pin ? pin : 32 - sum;
    if (!holds(shift)) {
        if (pin)
            set_error("the pinned packed split (force_shift, or GPAP_SHIFT) of %d does not hold "
                      "this formula (2N=%lld, longest clause %d): split %d|%d counts at most %d "
                      "literals a clause and needs 2N below %lld. 0 picks the formula's own",
                      pin, (long long)two_n, max_clause_len, pin, 32 - pin, packed_max_len(pin),
                      1ll << (32 - pin));
        else
            set_error("no packed split holds this formula: 2N=%lld needs a %d-bit sum field, "
                      "whose split counts at most %d literals a clause, and the longest has %d",
                      (long long)two_n, sum, sum < 32 ? packed_max_len(32 - sum) : 0,
                      max_clause_len);
        return GPAP_ERR_ENVELOPE;
    }
    *out = shift;
    return GPAP_OK;
}

extern "C" int32_t gpap_packed_shift(int32_t num_vars, int32_t max_clause_len) {
    int32_t shift = 0;
    return gpap::packed_shift(num_vars, max_clause_len, 0, &shift) == GPAP_OK ? shift : 0;
}

static gpap_status build(int32_t num_vars, const int32_t *flat, const int32_t *lens, int32_t m,
                         gpap_formula **out) {
    /* num_vars == 0 is legal and reachable: ELS can determine every variable. */
    *out = nullptr;
    if (num_vars < 0 || m < 0 || (m > 0 && (!flat || !lens))) {
        set_error("gpap_formula_from_clauses: bad arguments (num_vars=%d, num_clauses=%d)",
                  num_vars, m);
        return GPAP_ERR_ARG;
    }
    /* A literal index, and the bitmap's word count, are int32 everywhere. */
    if (num_vars > gpap::kMaxVars) {
        set_error("formula too large: %d variables exceeds the %d a literal index holds",
                  num_vars, gpap::kMaxVars);
        return GPAP_ERR_ARG;
    }
    /* Owned for the whole build: every vector operation below can throw. */
    std::unique_ptr<gpap_formula> f(new gpap_formula());
    f->num_vars = num_vars;

    /* Pass 1: drop empty clauses, validate every literal, and keep each clause's DISTINCT
     * literals. A clause is the set of its literals: counted twice, a repeated literal leaves its
     * clause one slot short of a unit forever, so BCP never forces it — (x | x | y) is built as
     * (x | y), and (x | x) as the unit x. Clause count and order do not change: clause indices
     * are the shape of every per-clause readout. A tautology keeps both of x and ~x, which are
     * different literals; the counter rule already makes it harmless. Every size, sum and list
     * below is computed from the distinct literals, so do not measure a clause before this. */
    const int64_t num_lits = 2ll * num_vars;
    std::vector<int32_t> keep_len;
    std::vector<const int32_t *> keep_ptr;
    keep_len.reserve(m);
    keep_ptr.reserve(m);
    std::vector<int32_t> merged;                     /* distinct literals of clauses that repeat */
    std::vector<std::pair<int32_t, size_t>> merged_at;   /* (kept clause, offset in `merged`) */
    {
        std::vector<int32_t> seen((size_t)num_lits, -1); /* literal -> last kept clause holding it */
        const int32_t *cur = flat;
        for (int32_t c = 0; c < m; ++c) {
            /* A negative length would walk `cur` backwards out of the caller's buffer. */
            if (lens[c] < 0) {
                set_error("clause %d has negative length %d", c, lens[c]);
                return GPAP_ERR_ARG;
            }
            if (lens[c] == 0) {
                f->has_empty_clause = 1;
                continue;
            }
            const int32_t kept = (int32_t)keep_len.size();
            int32_t distinct = 0;
            for (int32_t i = 0; i < lens[c]; ++i) {
                const int32_t li = lit_index(cur[i], num_vars);
                if (li < 0) {                          /* 0, or a variable past num_vars */
                    set_error("literal %d out of range for num_vars=%d", cur[i], num_vars);
                    return GPAP_ERR_ARG;
                }
                if (seen[(size_t)li] != kept) {
                    seen[(size_t)li] = kept;
                    ++distinct;
                }
            }
            keep_ptr.push_back(cur);
            if (distinct < lens[c]) {
                /* First occurrences in input order; -2 marks a literal already copied, and no
                 * kept clause index is negative. */
                merged_at.emplace_back(kept, merged.size());
                for (int32_t i = 0; i < lens[c]; ++i) {
                    int32_t &s = seen[(size_t)lit_index(cur[i], num_vars)];
                    if (s == kept) {
                        merged.push_back(cur[i]);
                        s = -2;
                    }
                }
            }
            keep_len.push_back(distinct);
            f->total_lits += distinct;
            if (distinct > f->max_clause_len) f->max_clause_len = distinct;
            cur += lens[c];
        }
    }
    /* Only now is `merged` final, so its addresses are stable. */
    for (const auto &ka : merged_at) keep_ptr[(size_t)ka.first] = merged.data() + ka.second;
    f->num_clauses = (int32_t)keep_len.size();
    /* The occurrence CSR indexes with int32, so past 2^31 literal slots its offsets wrap into
     * silent corruption. Checked against total_lits, which over-counts the CSR — conservative,
     * and the bound that keeps GPAP_OCC_BIN_TAG unambiguous (num_long <= total_lits). */
    if (f->total_lits > 0x7FFFFFFFll) {
        set_error("formula too large: %lld literal occurrences exceeds the int32 CSR limit",
                  (long long)f->total_lits);
        return GPAP_ERR_ARG;
    }

    /* The packed word's split for this shape, or 0 where none holds it: such a formula still
     * builds, and engine_create refuses it. An engine may pin another split (force_shift). */
    if (gpap::packed_shift(num_vars, f->max_clause_len, 0, &f->shift) != GPAP_OK) f->shift = 0;

    const int32_t M = f->num_clauses;
    f->clause_sizes.resize(M);
    f->lit_sum.resize(M);
    f->occ_offsets.assign(num_lits + 1, 0);
    f->occ_mid.assign((size_t)num_lits, 0);

    /* Pass 2: clause counters plus per-literal occurrence histograms of the NEGATED literal,
     * split by clause kind. Length-1 gets no occ entry (the construction flush asserts it into
     * the baseline bitmap), length-2 becomes an implication edge, length>=3 a packed word. */
    std::vector<int32_t> bin_cnt((size_t)num_lits, 0);
    for (int32_t c = 0; c < M; ++c) {
        const int32_t n = keep_len[c];
        const int32_t *lits = keep_ptr[c];
        uint32_t sum = 0;
        for (int32_t i = 0; i < n; ++i) {
            const int32_t li = lit_index(lits[i], num_vars);   /* in range: pass 1 checked */
            sum += (uint32_t)li;
            if (n == 2)
                bin_cnt[(size_t)(li ^ 1)] += 1;
            else if (gpap::is_long_clause(n))
                f->occ_offsets[(li ^ 1) + 1] += 1;
        }
        f->clause_sizes[c] = n;
        f->lit_sum[c] = (int32_t)sum;             /* exact bit pattern mod 2^32 */
    }
    /* occ_offsets[l+1] holds l's long count: fold the binary count in, prefix-sum, mark splits. */
    for (int64_t l = 0; l < num_lits; ++l) f->occ_offsets[l + 1] += bin_cnt[(size_t)l];
    for (int64_t l = 0; l < num_lits; ++l) f->occ_offsets[l + 1] += f->occ_offsets[l];
    for (int64_t l = 0; l < num_lits; ++l)
        f->occ_mid[(size_t)l] = f->occ_offsets[l] + bin_cnt[(size_t)l];
    f->occ_clauses.resize((size_t)f->occ_offsets[num_lits]);

    /* Pass 3: counting-sort fill, clause-ascending per kind, plus the per-kind side lists. */
    std::vector<int32_t> bin_cur(f->occ_offsets.begin(), f->occ_offsets.end() - 1);
    std::vector<int32_t> long_cur(f->occ_mid.begin(), f->occ_mid.end());
    int32_t long_id = 0;
    for (int32_t c = 0; c < M; ++c) {
        const int32_t n = keep_len[c];
        const int32_t *lits = keep_ptr[c];
        if (n == 1) {
            f->unit_lits.push_back(lit_index(lits[0], num_vars));
        } else if (n == 2) {
            /* Binary payloads carry GPAP_OCC_BIN_TAG (the sign bit): a literal index needs 24
             * bits and a long payload is below num_long <= INT32_MAX, so the bit is free for
             * both and the WAVE kernel classifies an entry from the value it already loaded.
             * occ_mid still bounds the scalar split, the CLEAN restore and SOFT. */
            const int32_t a = lit_index(lits[0], num_vars), b = lit_index(lits[1], num_vars);
            f->occ_clauses[(size_t)bin_cur[(size_t)(a ^ 1)]++] = b | GPAP_OCC_BIN_TAG;
            f->occ_clauses[(size_t)bin_cur[(size_t)(b ^ 1)]++] = a | GPAP_OCC_BIN_TAG;
            f->bin_pairs.push_back(a < b ? a : b);
            f->bin_pairs.push_back(a < b ? b : a);
        } else {
            for (int32_t i = 0; i < n; ++i)
                f->occ_clauses[(size_t)long_cur[(size_t)(lit_index(lits[i], num_vars) ^ 1)]++] =
                    long_id;
            ++long_id;
        }
    }
    f->num_long = long_id;
    f->num_bin = (int32_t)(f->bin_pairs.size() / 2);

    /* The kind/slot map (gpap_internal.hpp): one cursor walk, indexed by the readout and the
     * flat clause read-back instead of re-deriving the ordering rule. */
    f->sat_src.resize((size_t)M);
    for (int32_t c = 0, li = 0, bi = 0, ui = 0; c < M; ++c) {
        const int32_t n = f->clause_sizes[(size_t)c];
        if (gpap::is_long_clause(n)) f->sat_src[(size_t)c] = li++;
        else if (n == 2) f->sat_src[(size_t)c] = -(bi++) - 1;
        else f->sat_src[(size_t)c] = -(f->num_bin + ui++) - 1;
    }

    /* Packed initial word — LONG clauses only (binary/unit clauses have no per-row state). */
    gpap::pack_long_init(f.get(), f->shift, f->packed_init);
    *out = f.release();
    return GPAP_OK;
}

extern "C" gpap_status gpap_formula_from_clauses(int32_t num_vars, const int32_t *flat_lits,
                                                 const int32_t *clause_lens, int32_t num_clauses,
                                                 gpap_formula **out) {
    if (!out) return GPAP_ERR_ARG;
    /* guard_entry: the caller's counts size every container below (gpap_internal.hpp). */
    return gpap::guard_entry("gpap_formula_from_clauses", [&] {
        return build(num_vars, flat_lits, clause_lens, num_clauses, out);
    });
}

static gpap_status from_dimacs(const char *path, gpap_formula **out) {
    /* Cleared up front: the tokenizer has a dozen early GPAP_ERR_IO returns, and a caller's
       cleanup would free whatever the variable held before the call. */
    *out = nullptr;
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        set_error("cannot open '%s'", path);
        return GPAP_ERR_IO;
    }
    /* Read to EOF; do not size the buffer from ftell(), which breaks both ways: fopen succeeds
     * on a DIRECTORY, where ftell reports LONG_MAX and the sized allocation throws out through
     * this extern "C" boundary into std::terminate(); and it cannot size a FIFO or procfs, where
     * the read is skipped and the caller silently gets the EMPTY formula. It is a hint only. */
    std::string buf;
    if (fseek(fp, 0, SEEK_END) == 0) {
        const long hint = ftell(fp);
        /* 1LL, not 1L (`1L << 40` is undefined at 32-bit long); the cap keeps a bad ftell out. */
        if (hint > 0 && (long long)hint < (1LL << 40)) buf.reserve((size_t)hint);
        rewind(fp);
    }
    {
        std::vector<char> chunk(1 << 16);   /* heap: 64 KB overflows a small thread stack */
        for (;;) {
            /* fread returns short only at EOF or on error, so this is a complete read. */
            const size_t n = fread(chunk.data(), 1, chunk.size(), fp);
            if (n) buf.append(chunk.data(), n);
            if (n < chunk.size()) break;
        }
    }
    const bool read_failed = ferror(fp) != 0;
    fclose(fp);
    if (read_failed) {
        set_error("cannot read '%s' — is it a directory?", path);
        return GPAP_ERR_IO;
    }

    /* Token stream: clauses are 0-TERMINATED, not line-based; 'c' comments and the SATLIB '%'
     * end marker are line-wise; N = max(header N, highest variable used), so variables appearing
     * only in `c ind` lines keep their slots. Strict on corruption, lenient on structure: any
     * token that is not a literal, comment, header or '%' trailer is a parse error naming the
     * line, since dropping it turns a corrupt file into a DIFFERENT formula. Tolerated: a
     * missing or disagreeing header, an unterminated final clause, tautological clauses. */
    std::vector<int32_t> toks;
    std::vector<int32_t> support;
    int32_t header_n = 0;
    bool seen_header = false;
    long line = 1;
    const char *p = buf.c_str(), *end = p + buf.size();
    bool at_line_start = true;
    while (p < end) {
        if (*p == ' ' || *p == '\t' || *p == '\r') { ++p; continue; }
        if (*p == '\n') { ++p; ++line; at_line_start = true; continue; }
        if (at_line_start && (*p == 'c' || *p == 'p' || *p == '%')) {
            const char c0 = *p;
            const char *line_end = (const char *)memchr(p, '\n', (size_t)(end - p));
            if (!line_end) line_end = end;
            if (c0 == '%') break;
            if (c0 == 'p') {
                /* sscanf is not line-bounded: scan a copy of the line. */
                const std::string hline(p, line_end);
                int n = 0, m = 0;
                if (sscanf(hline.c_str(), "p cnf %d %d", &n, &m) != 2 || n < 0 || m < 0) {
                    set_error("'%s' line %ld: malformed header (expected 'p cnf <vars> "
                              "<clauses>')", path, line);
                    return GPAP_ERR_IO;
                }
                /* A repeated identical header is harmless; two that DISAGREE are corruption. */
                if (seen_header && n != header_n) {
                    set_error("'%s' line %ld: conflicting 'p cnf' header (%d vars after a "
                              "header declaring %d)", path, line, n, header_n);
                    return GPAP_ERR_IO;
                }
                seen_header = true;
                header_n = n;
            } else if (c0 == 'c') {
                /* Independent support: `c ind <v...> 0` or `cr <v...>`; else a comment. */
                const char *q = nullptr;
                if ((size_t)(line_end - p) > 5 && strncmp(p, "c ind", 5) == 0)
                    q = p + 5;
                else if ((size_t)(line_end - p) > 2 && p[1] == 'r' &&
                         (p[2] == ' ' || p[2] == '\t'))
                    q = p + 2;
                while (q && q < line_end) {
                    char *tail = nullptr;
                    errno = 0;
                    const long v = strtol(q, &tail, 10);
                    /* `tail > line_end`: strtol skips \r and \n, so a cursor left short of the
                     * newline parses across it and widens the support. */
                    if (tail == q || tail > line_end) break;
                    q = tail;
                    /* The magnitude in int64, range-checked BEFORE it is negated or narrowed:
                     * `-v` at LONG_MIN is undefined (strtol sets no ERANGE) and an int32 cast of
                     * an oversized value wraps into a plausible variable. Out-of-range values
                     * are dropped, matching the `>= nv` trim below. */
                    if (errno == ERANGE || v == 0 || v > INT32_MAX || v < -(long)INT32_MAX)
                        continue;
                    support.push_back((int32_t)(v > 0 ? v : -v) - 1);
                }
            }
            p = line_end;
            continue;
        }
        at_line_start = false;
        if (*p == '-' || (*p >= '0' && *p <= '9')) {
            const bool neg = (*p == '-');
            char *tail = nullptr;
            errno = 0;
            long v = strtol(p, &tail, 10);
            if (tail == p) {                       /* '-' followed by a non-digit */
                set_error("'%s' line %ld: stray '-' is not a literal", path, line);
                return GPAP_ERR_IO;
            }
            if (errno == ERANGE || v > INT32_MAX || v < -(long)INT32_MAX) {
                set_error("'%s' line %ld: literal magnitude exceeds %d", path, line, INT32_MAX);
                return GPAP_ERR_IO;
            }
            if (v == 0 && neg) {                   /* '-0' is a typo, not a terminator */
                set_error("'%s' line %ld: '-0' is not a literal (0 alone terminates a clause)",
                          path, line);
                return GPAP_ERR_IO;
            }
            if (tail < end && *tail != ' ' && *tail != '\t' && *tail != '\r' && *tail != '\n') {
                set_error("'%s' line %ld: malformed token — unexpected '%c' after a literal",
                          path, line, *tail);
                return GPAP_ERR_IO;
            }
            toks.push_back((int32_t)v);
            p = tail;
        } else {
            set_error("'%s' line %ld: unexpected character '%c' — not DIMACS (comments start "
                      "with 'c' at the beginning of a line)", path, line, *p);
            return GPAP_ERR_IO;
        }
    }

    std::vector<int32_t> flat, lens;
    flat.reserve(toks.size());
    int32_t max_var = 0, cur = 0;
    for (int32_t t : toks) {
        if (t == 0) {
            lens.push_back(cur);
            cur = 0;
        } else {
            flat.push_back(t);
            ++cur;
            const int32_t a = t < 0 ? -t : t;
            if (a > max_var) max_var = a;
        }
    }
    if (cur) lens.push_back(cur);      /* unterminated final clause */

    const int32_t nv = header_n > max_var ? header_n : max_var;   /* 0 => empty formula, legal */
    gpap_status st = build(nv, flat.data(), lens.data(), (int32_t)lens.size(), out);
    if (st == GPAP_OK && !support.empty()) {
        std::sort(support.begin(), support.end());
        support.erase(std::unique(support.begin(), support.end()), support.end());
        while (!support.empty() && support.back() >= nv) support.pop_back();
        (*out)->support = std::move(support);
    }
    return st;
}

/* The file's contents size every container here, so this is the other side of guard_entry. */
extern "C" gpap_status gpap_formula_from_dimacs(const char *path, gpap_formula **out) {
    if (!path || !out) return GPAP_ERR_ARG;
    return gpap::guard_entry("gpap_formula_from_dimacs", [&] { return from_dimacs(path, out); });
}

extern "C" void gpap_formula_info_get(const gpap_formula *f, gpap_formula_info *out) {
    if (!f || !out) return;
    out->num_vars = f->num_vars;
    out->num_clauses = f->num_clauses;
    out->max_clause_len = f->max_clause_len;
    out->shift = f->shift;
    out->has_empty_clause = f->has_empty_clause;
    out->total_lits = f->total_lits;
    out->num_bin = f->num_bin;
    out->num_long = f->num_long;
}

extern "C" void gpap_formula_free(gpap_formula *f) { delete f; }

extern "C" gpap_status gpap_formula_occ(const gpap_formula *f, int32_t *offsets_out,
                                        int32_t *mid_out, int32_t *clauses_out,
                                        int32_t *n_offsets, int64_t *n_clauses) {
    if (!f) return GPAP_ERR_ARG;
    /* mid is (2N,) = n_offsets - 1, so it needs no size of its own. */
    if (n_offsets) *n_offsets = (int32_t)f->occ_offsets.size();
    if (n_clauses) *n_clauses = (int64_t)f->occ_clauses.size();
    /* EVERY copy is guarded on non-empty: `data()` on an empty vector may be nullptr and
     * `memcpy(dst, nullptr, 0)` is undefined even at length 0. `occ_offsets` needs none. */
    if (offsets_out)
        memcpy(offsets_out, f->occ_offsets.data(), f->occ_offsets.size() * sizeof(int32_t));
    if (mid_out && !f->occ_mid.empty())
        memcpy(mid_out, f->occ_mid.data(), f->occ_mid.size() * sizeof(int32_t));
    if (clauses_out && !f->occ_clauses.empty())
        memcpy(clauses_out, f->occ_clauses.data(), f->occ_clauses.size() * sizeof(int32_t));
    return GPAP_OK;
}

extern "C" gpap_status gpap_formula_clause_arrays(const gpap_formula *f, int32_t *sizes_out,
                                                  int32_t *lit_sum_out) {
    if (!f) return GPAP_ERR_ARG;
    /* Guarded on non-empty as in gpap_formula_occ: a null memcpy source is UB at any length. */
    if (sizes_out && !f->clause_sizes.empty())
        memcpy(sizes_out, f->clause_sizes.data(), f->clause_sizes.size() * sizeof(int32_t));
    if (lit_sum_out && !f->lit_sum.empty())
        memcpy(lit_sum_out, f->lit_sum.data(), f->lit_sum.size() * sizeof(int32_t));
    return GPAP_OK;
}

extern "C" gpap_status gpap_formula_clauses(const gpap_formula *f, int32_t *lits_out,
                                            int64_t *n_lits) {
    if (!f) return GPAP_ERR_ARG;
    if (n_lits) *n_lits = f->total_lits;
    if (!lits_out) return GPAP_OK;
    /* Reconstructed in the ORIGINAL clause order from the per-kind lists (aligned with
     * clause_sizes). Long clauses come back by inverting the long occ sub-ranges: entry (l, j)
     * says long clause j contains l^1, so order is ascending (each literal once: build()
     * keeps a clause's distinct literals). */
    std::vector<int64_t> long_pos(static_cast<size_t>(f->num_long), 0);  /* long id -> write pos */
    int64_t pos = 0;
    for (int32_t c = 0; c < f->num_clauses; ++c) {
        const int32_t n = f->clause_sizes[static_cast<size_t>(c)];
        const int32_t src = f->sat_src[static_cast<size_t>(c)];
        if (src >= 0) {                            /* long: filled by the occ inversion below */
            long_pos[static_cast<size_t>(src)] = pos;
        } else {
            const int32_t p = -src - 1;            /* merged pair index */
            if (p < f->num_bin)
                for (int i = 0; i < 2; ++i)
                    lits_out[pos + i] =
                        dimacs_from_lit_index(f->bin_pairs[static_cast<size_t>(2 * p + i)]);
            else
                lits_out[pos] = dimacs_from_lit_index(
                    f->unit_lits[static_cast<size_t>(p - f->num_bin)]);
        }
        pos += n;
    }
    const int64_t num_lits = 2ll * f->num_vars;
    for (int64_t l = 0; l < num_lits; ++l) {
        const int64_t in_clause = l ^ 1;                       /* the literal the clause holds */
        const int32_t dimacs = dimacs_from_lit_index(static_cast<int32_t>(in_clause));
        for (int32_t k = f->occ_mid[static_cast<size_t>(l)];
             k < f->occ_offsets[static_cast<size_t>(l) + 1]; ++k)
            lits_out[long_pos[static_cast<size_t>(f->occ_clauses[static_cast<size_t>(k)])]++] =
                dimacs;
    }
    return GPAP_OK;
}

extern "C" gpap_status gpap_formula_support(const gpap_formula *f, int32_t *out, int32_t *count) {
    if (!f) return GPAP_ERR_ARG;
    if (count) *count = (int32_t)f->support.size();
    if (out && !f->support.empty())
        memcpy(out, f->support.data(), f->support.size() * sizeof(int32_t));
    return GPAP_OK;
}
