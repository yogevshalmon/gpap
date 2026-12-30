/* GPAP's BCP kernels in OpenCL C: the fixpoint kernels of bcp.py (scalar and WAVE, plain and
 * CLEAN), its queue, the failed-literal fixpoint's probes and the fold's rebase, its vivify
 * kernels, and the support kernels of helpers.py, for a GPU library that cannot load Triton's
 * binaries.
 *
 * BUILD INPUT: CMake embeds this file in libgpap as a string; the OpenCL plug
 * (cpp/src/gpu_opencl.cpp) compiles it on the device at first use.
 *
 * bcp.py and helpers.py are the REFERENCE. Every function here names the Triton function it
 * translates and keeps its contract (the docstring there); a change of behaviour there must be
 * mirrored here, a speed change need not be. Propagation reaches the same fixpoint in any
 * order, so the two must agree exactly on conflict flags, and on the assignment and counters
 * of every row without a conflict (tests/engine/test_opencl_backend.py).
 *
 * What differs from the Triton source, and why:
 *   * A SCALAR KERNEL (.w0) GIVES A ROW ONE WORK ITEM, where Triton gives it a 32-thread
 *     program: no lanes, no lane races and no atomics.
 *   * A WAVE KERNEL (.w1) GIVES A ROW ONE WORK GROUP of GPAP_WAVE_W work items, and declares
 *     that size, so no other launch is accepted. Triton's lanes talk through warp shuffles,
 *     which OpenCL C does not have; here they share a few words of local memory and meet at
 *     barriers (gpap_wave_row).
 *   * SCALARS TRAVEL IN A BUFFER. A kernel's first argument is its parameter block `prm` of
 *     64-bit slots, because some hosts pass buffers only:
 *         prm[0], prm[1]   the work extent (n0, n1): rows, or rows x columns
 *         prm[2]           columns one work item covers (the row-x-column kernels; the others
 *                          ignore it)
 *         prm[3 + j]       rows per piece of the kernel's j-th row buffer (below), j < 3
 *         prm[6 + i]       the i-th scalar of the Triton signature
 *     The buffers of the Triton signature follow, in its order.
 *   * A ROW BUFFER MAY COME IN PIECES. A device limits one buffer's size, and the row state
 *     (K rows each) may be larger, so the plug may hold a row buffer in up to GPAP_PIECES
 *     buffers of whole rows (Gpu::alloc_rows, gpap/gpu_api.hpp). The engine splits the packed
 *     words and the trail; the bitmap, narrower than a sixteenth of a trail row, comes as one
 *     piece. Such an argument is GPAP_PIECES parameters (GPAP_ROW_PARAMS); the kernel gathers
 *     them with their rows per piece (GPAP_ROW_SET) and finds a row's piece once, through
 *     gpap_row, before any loop. A kernel takes at most three row buffers, and the plug's
 *     kernel list marks the same arguments (`kSpecs` in gpap/opencl_launch.hpp;
 *     tests/engine/test_opencl_backend.py checks the two agree). Its other arguments that index
 *     rows (flags, counters) are one buffer each. The plug compiles this file for one piece,
 *     which every launch whose row buffers are each one buffer runs, and on a device that takes
 *     more, for its pieces too. With one piece gpap_row is the base plus the row's offset and
 *     the struct folds away: the code it compiles to was checked against the kernels' before the
 *     split (docs/findings/OPENCL_FINDINGS.md §18). The Triton kernels index one buffer: CUDA
 *     sets no such limit.
 *   * EVERY LAUNCH IS ONE-DIMENSIONAL. A row-x-column kernel numbers its work items
 *     row * blocks + block (GPAP_GRID_ITEM), because a second launch dimension is limited to
 *     65,535 groups on implementations built over CUDA, and a batch has more rows than that.
 *   * THE LAUNCH IS ROUNDED UP to whole work groups, so every kernel checks its ids against
 *     the extent before touching memory.
 *   * WORDS ARE UNSIGNED. The packed word's sum field wraps off the top by design; that is
 *     defined for `uint` and `ulong` and undefined for the signed types in C.
 *   * MARKS ARE ATOMICS. The fixpoint's probe rows read and stamp one shared word per literal
 *     and race for it by design (gpap_mark_*), and a marking vivify call's rows stamp one per
 *     long clause (gpap_use). Triton does both with plain loads and stores; in OpenCL C two
 *     work items that touch one word without an atomic are a data race, which the Oclgrind check
 *     reports (docs/OPENCL.md), so here every access is one.
 *
 *   * THE QUEUE STOPS AT A DEADLINE ON THE DEVICE'S CLOCK, which OpenCL C 1.2 cannot read: the
 *     plug compiles this file with NVIDIA's clock where the device has it (GPAP_CLOCK_PTX, "the
 *     device clock" below), and without it a queued launch never stops early and the plug
 *     lists no clock.
 *
 * Plain OpenCL C 1.2 with no extension unless a macro asks for one (a clock; the int64 word's
 * atomics, "the packed word" below), and host macros that all default to that (GPAP_PIECES to
 * one piece, no clock, the int32 word), so the same file runs under libgpap's OpenCL plug,
 * under another host's loader and on a CPU implementation. Not ported: the trajectory
 * (sampling) kernel. */

#define GPAP_PRM_N0 0
#define GPAP_PRM_N1 1
#define GPAP_PRM_CHUNK 2
#define GPAP_PRM_ROWS 3                 /* prm[3 + j]: rows per piece of row buffer j */
#define GPAP_PRM_ARG 6

/* ------------------------------------------------------------------ row buffers in pieces */

/* The plug compiles this file with -D GPAP_PIECES=1, and again with the pieces one row buffer
 * may span on the device. At most 16, the plug's kMaxPieces: gpap_row's chain of compares grows
 * with it, and how long a chain costs nothing on a GPU is measured only as far as
 * docs/findings/OPENCL_FINDINGS.md §17 says. The argument bytes the pieces take stay under what
 * OpenCL 1.2 allows (device_pieces in the plug). */
#ifndef GPAP_PIECES
#define GPAP_PIECES 1
#endif
#if GPAP_PIECES < 1 || GPAP_PIECES > 16
#error "GPAP_PIECES must be between 1 and 16"
#endif

/* A row buffer: its pieces and the rows each holds (the last may hold fewer). A buffer in one
 * piece comes with rows = 2^62, so every row is row k of piece 0. */
typedef struct {
    __global uint *piece[GPAP_PIECES];
    long rows;
} gpap_rows;

/* Row k of a row buffer of rows `width` words wide. A piece holds whole rows, so the row is in
 * one piece; called once per row, never inside a loop over its words. No division: a 64-bit
 * one is a long subroutine on a GPU, and a kernel that runs short rows (a probe chunk, and the
 * broadcast of every reset, once per work item) pays it on every row. GPAP_PIECES is a
 * constant, so the loop unrolls into compares and selects; a buffer in one piece takes none of
 * its steps (rows = 2^62). */
__global uint *gpap_row(const gpap_rows *b, long k, const long width)
{
    __global uint *base = b->piece[0];
    for (int p = 1; p < GPAP_PIECES; ++p)
        if (k >= b->rows) {
            k -= b->rows;
            base = b->piece[p];
        }
    return base + k * width;
}

#define GPAP_CAT_(a, b) a##b
#define GPAP_CAT(a, b) GPAP_CAT_(a, b)
#define GPAP_P1(n) __global uint *n##_0
#define GPAP_P2(n) GPAP_P1(n), __global uint *n##_1
#define GPAP_P3(n) GPAP_P2(n), __global uint *n##_2
#define GPAP_P4(n) GPAP_P3(n), __global uint *n##_3
#define GPAP_P5(n) GPAP_P4(n), __global uint *n##_4
#define GPAP_P6(n) GPAP_P5(n), __global uint *n##_5
#define GPAP_P7(n) GPAP_P6(n), __global uint *n##_6
#define GPAP_P8(n) GPAP_P7(n), __global uint *n##_7
#define GPAP_P9(n) GPAP_P8(n), __global uint *n##_8
#define GPAP_P10(n) GPAP_P9(n), __global uint *n##_9
#define GPAP_P11(n) GPAP_P10(n), __global uint *n##_10
#define GPAP_P12(n) GPAP_P11(n), __global uint *n##_11
#define GPAP_P13(n) GPAP_P12(n), __global uint *n##_12
#define GPAP_P14(n) GPAP_P13(n), __global uint *n##_13
#define GPAP_P15(n) GPAP_P14(n), __global uint *n##_14
#define GPAP_P16(n) GPAP_P15(n), __global uint *n##_15
#define GPAP_N1(n) n##_0
#define GPAP_N2(n) GPAP_N1(n), n##_1
#define GPAP_N3(n) GPAP_N2(n), n##_2
#define GPAP_N4(n) GPAP_N3(n), n##_3
#define GPAP_N5(n) GPAP_N4(n), n##_4
#define GPAP_N6(n) GPAP_N5(n), n##_5
#define GPAP_N7(n) GPAP_N6(n), n##_6
#define GPAP_N8(n) GPAP_N7(n), n##_7
#define GPAP_N9(n) GPAP_N8(n), n##_8
#define GPAP_N10(n) GPAP_N9(n), n##_9
#define GPAP_N11(n) GPAP_N10(n), n##_10
#define GPAP_N12(n) GPAP_N11(n), n##_11
#define GPAP_N13(n) GPAP_N12(n), n##_12
#define GPAP_N14(n) GPAP_N13(n), n##_13
#define GPAP_N15(n) GPAP_N14(n), n##_14
#define GPAP_N16(n) GPAP_N15(n), n##_15
/* A row buffer argument `n`: its GPAP_PIECES parameters n_0, n_1, ... */
#define GPAP_ROW_PARAMS(n) GPAP_CAT(GPAP_P, GPAP_PIECES)(n)
/* The gpap_rows of argument `n`, the kernel's row buffer number `slot` (prm[3 + slot]). */
#define GPAP_ROW_SET(n, slot) {{GPAP_CAT(GPAP_N, GPAP_PIECES)(n)}, prm[GPAP_PRM_ROWS + (slot)]}

/* ------------------------------------------------------------------ the packed word */

/* THE PACKED WORD'S LAYOUT (bcp.py::_fields; the engine picks it, gpap_packed_shift). The plug
 * compiles this file for the int32 word, whose split is the last scalar of every kernel that
 * reads a word, so one program runs every split. For a formula no int32 split holds it
 * compiles the file again with -D GPAP_WORD64: the int64 word, always split 32|32 (the scalar
 * is still passed, and not read). That second program holds the kernels that take a packed
 * word and nothing else, under the other tag of their keys (.p64 for .p32).
 * A WAVE kernel updates a packed word with an atomic, which for an int64 word is the extension
 * cl_khr_int64_base_atomics. The plug adds -D GPAP_WORD64_ATOMICS where the device lists it,
 * and the int64 WAVE kernels exist only there; elsewhere the int64 word has the scalar kernels
 * and the rebase alone, as a device that cannot form a WAVE work group has of either word. */
#ifdef GPAP_WORD64
typedef ulong gpap_word;
#define GPAP_WORD_BITS 64
#define GPAP_WORD_INTS 2                /* a packed row of M words is 2 M of its buffer's uints */
#define GPAP_WORD_TAG _p64
#define GPAP_SPLIT(prm, i) 32
#ifdef GPAP_WORD64_ATOMICS
#pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable
#define GPAP_WORD_SUB(p, v) atom_sub((volatile __global ulong *)(p), (v))
#define GPAP_WAVE_WORD 1
#endif
#else
typedef uint gpap_word;
#define GPAP_WORD_BITS 32
#define GPAP_WORD_INTS 1
#define GPAP_WORD_TAG _p32
#define GPAP_SPLIT(prm, i) ((int)(prm)[GPAP_PRM_ARG + (i)])
#define GPAP_WORD_SUB(p, v) atomic_sub((volatile __global uint *)(p), (v))
#define GPAP_WAVE_WORD 1
#endif

/* The kernel function of the key family.<tag> or family.<tag>.<rest>: gpap_fixpoint_p32_w0. */
#define GPAP_KEY0(family) GPAP_CAT(gpap_##family, GPAP_WORD_TAG)
#define GPAP_KEY(family, rest) GPAP_CAT(GPAP_KEY0(family), rest)

/* Row k of the packed words, M words a row. */
__global gpap_word *gpap_word_row(const gpap_rows *b, const long k, const long M)
{
    return (__global gpap_word *)gpap_row(b, k, M * GPAP_WORD_INTS);
}

/* Most work items one reduction group may have (gpap_sum_i8_to, gpap_sum_i32_acc). */
#define GPAP_GROUP_MAX 256

/* A row-x-column kernel's work item: its ROW and its first column COL0, from the flat id. The
 * columns are cut into blocks of prm[2]; item id = row * blocks + block. */
#define GPAP_GRID_ITEM(prm, ROW, COL0)                                                        \
    const long _blocks = (prm[GPAP_PRM_N1] + prm[GPAP_PRM_CHUNK] - 1) / prm[GPAP_PRM_CHUNK]; \
    const long ROW = (long)get_global_id(0) / _blocks;                                        \
    const long COL0 = ((long)get_global_id(0) % _blocks) * prm[GPAP_PRM_CHUNK];

/* The trail cursor and the two results _propagate carries: Triton returns them as a tuple. */
typedef struct {
    int head, tail, conflict, nops;
} gpap_trail;

/* The forced-literal push both halves of _propagate share: literal `forced` must become TRUE.
 * One load of its bitmap word answers already-true (nothing to do), contradiction (conflict)
 * and free (set the bit, queue the literal). */
void gpap_push(__global uint *ab_row, __global int *trail_row, const int forced, gpap_trail *t,
               const int TRAIL_CAP)
{
    const uint w = ab_row[forced >> 5];
    const uint bit = 1u << (forced & 31);
    if ((w & bit) != 0u) return;
    if ((w & (1u << ((forced ^ 1) & 31))) != 0u) {
        t->conflict = 1;
    } else if (t->tail < TRAIL_CAP) {
        ab_row[forced >> 5] = w | bit;
        trail_row[t->tail] = forced;
        t->tail += 1;
    } else {
        t->conflict = 1;          /* unreachable: a variable enters the trail once, cap >= N */
    }
}

/* bcp.py::_wave_propagate's stamp: a call with a STAMP (not 0) puts it on every long clause that
 * was the first to set a literal, or that conflicted. `pay` is the occurrence entry, negative for
 * a binary one, which has no word and no mark. Rows race to store one value, which none reads.
 * Every kernel but the vivify ones passes 0 and 0. */
void gpap_use(__global int *use, const int pay, const int STAMP)
{
    if (STAMP != 0 && pay >= 0) atomic_xchg((volatile __global int *)(use + pay), STAMP);
}

/* bcp.py::_propagate — pop literals off the trail and BCP to fixpoint (or conflict) on the
 * packed row. Each occ[lit] segment is [BINARY | LONG], split at occ_mid[lit]; a binary
 * entry's payload IS the forced literal, a long entry's is the clause index. */
void gpap_propagate(__global gpap_word *st_row, __global uint *ab_row, __global int *trail_row,
                    __global const int *occ_off, __global const int *occ_mid,
                    __global const int *occ_cls, gpap_trail *t, const int TRAIL_CAP,
                    const int SHIFT, __global int *use, const int STAMP)
{
    const gpap_word SAT_MASK = ((gpap_word)1 << SHIFT) - 1;
    const gpap_word SUM_MASK = ((gpap_word)1 << (GPAP_WORD_BITS - SHIFT)) - 1;
    while (t->head < t->tail && t->conflict == 0) {
        const int lit = trail_row[t->head];
        t->head += 1;
        const uint neg = (uint)(lit ^ 1);
        const int start = occ_off[lit];
        const int mid = occ_mid[lit];
        const int end = occ_off[lit + 1];
        t->nops += end - start;
        int o = start;
        while (o < mid && t->conflict == 0) {   /* binary prefix: payload IS the forced lit */
            gpap_push(ab_row, trail_row, occ_cls[o] & 0x7FFFFFFF, t, TRAIL_CAP);
            o += 1;
        }
        o = mid;
        while (o < end && t->conflict == 0) {   /* long suffix: packed clause words */
            const int c = occ_cls[o];
            const int before = t->tail;
            const gpap_word st = st_row[c] - 1 - ((gpap_word)neg << SHIFT);
            st_row[c] = st;
            const gpap_word sat = st & SAT_MASK;
            if (sat == 0)
                t->conflict = 1;
            else if (sat == 1)                  /* unit: remaining literal IS the sum field */
                gpap_push(ab_row, trail_row, (int)((st >> SHIFT) & SUM_MASK), t, TRAIL_CAP);
            if (t->tail != before || t->conflict != 0) gpap_use(use, c, STAMP);
            o += 1;
        }
    }
}

/* bcp.py::_seed: assign the literals of row `r` of an (R, B) int32 matrix of literal indices,
 * -1 = padding, and queue them: a fixpoint row's decisions (r = the row) or a queued job's
 * (r = the job). Leaves the cursor at tail = the decisions assigned, conflict = a literal
 * already false. */
void gpap_seed(__global uint *ab_row, __global int *trail_row, __global const int *dec,
               const long r, const int B, gpap_trail *t)
{
    t->head = 0;
    t->tail = 0;
    t->conflict = 0;
    t->nops = 0;
    for (int j = 0; j < B; ++j) {
        const int lit = dec[r * (long)B + j];
        if (lit >= 0 && t->conflict == 0) {
            const uint w = ab_row[lit >> 5];        /* lit and lit^1 share this word */
            if ((w & (1u << ((lit ^ 1) & 31))) != 0u) {
                t->conflict = 1;                    /* contradicts existing / earlier seed */
            } else if ((w & (1u << (lit & 31))) == 0u) {
                ab_row[lit >> 5] = w | (1u << (lit & 31));
                trail_row[t->tail] = lit;
                t->tail += 1;
            }
        }
    }
}

/* The last lines of bcp.py::_seed_and_propagate: the row's flags and its three counters. */
void gpap_row_results(const long k, __global char *active, __global char *conflict,
                      __global int *nprops, __global int *nops, __global int *ndecs,
                      const int tail, const int conflicted, const int n_ops, const int decided)
{
    if (conflicted != 0) {
        conflict[k] = 1;
        active[k] = 0;
    }
    nprops[k] = tail;
    nops[k] = n_ops;
    ndecs[k] = decided;
}

/* bcp.py::_clean_packed, on one work item — the CLEAN tail: rewrite every packed word this row
 * can have touched back to the baseline `init`. Packed writes only happen in the occurrence
 * walk of literals popped from the trail, so the long sub-ranges of trail[0..tail) cover them,
 * on surviving and conflicted rows alike. A row whose walk exceeds M/8 copies the whole row. */
void gpap_clean_packed(__global gpap_word *st_row, __global const gpap_word *init,
                       __global const int *trail_row, __global const int *occ_off,
                       __global const int *occ_mid, __global const int *occ_cls,
                       const int tail, const long M)
{
    long total = 0;
    for (int t = 0; t < tail; ++t) {
        const int lit = trail_row[t];
        total += occ_off[lit + 1] - occ_mid[lit];
    }
    if (total > M / 8) {
        for (long j = 0; j < M; ++j) st_row[j] = init[j];
        return;
    }
    for (int t = 0; t < tail; ++t) {
        const int lit = trail_row[t];
        const int end = occ_off[lit + 1];
        for (int o = occ_mid[lit]; o < end; ++o) {
            const int c = occ_cls[o];
            st_row[c] = init[c];
        }
    }
}

/* bcp.py::_bcp_fixpoint_kernel and _bcp_fixpoint_clean_kernel, WAVE = 0: seed row k, propagate
 * to fixpoint, write the flags and counters; with CLEAN, then restore the packed row (`init`
 * is read only then). One work item per row. */
void gpap_scalar_row(__global const long *prm, const gpap_rows *st, const gpap_rows *ab,
                     __global char *active, __global char *conflict, __global const int *dec,
                     __global const int *occ_off, __global const int *occ_mid,
                     __global const int *occ_cls, __global const gpap_word *init,
                     const gpap_rows *trail, __global int *nprops, __global int *nops,
                     __global int *ndecs, const int SHIFT, const int CLEAN)
{
    const long k = (long)get_global_id(0);
    if (k >= prm[GPAP_PRM_N0]) return;
    const long M = prm[GPAP_PRM_ARG + 0];
    const long NW = prm[GPAP_PRM_ARG + 1];
    const int B = (int)prm[GPAP_PRM_ARG + 2];
    const int TRAIL_CAP = (int)prm[GPAP_PRM_ARG + 3];
    if (active[k] == 0) return;
    __global gpap_word *st_row = gpap_word_row(st, k, M);
    __global uint *ab_row = gpap_row(ab, k, NW);
    __global int *trail_row = (__global int *)gpap_row(trail, k, TRAIL_CAP);

    gpap_trail t;
    gpap_seed(ab_row, trail_row, dec, k, B, &t);
    const int decided = t.tail;                     /* seeds assigned so far ARE the decisions */
    gpap_propagate(st_row, ab_row, trail_row, occ_off, occ_mid, occ_cls, &t, TRAIL_CAP, SHIFT, 0,
                   0);
    gpap_row_results(k, active, conflict, nprops, nops, ndecs, t.tail, t.conflict, t.nops,
                     decided);
    if (CLEAN)
        gpap_clean_packed(st_row, init, trail_row, occ_off, occ_mid, occ_cls, t.tail, M);
}

/* ------------------------------------------------------------------ the WAVE kernels */

/* Lanes per row: a .w1 kernel runs one work group of exactly this many items per row (item id
 * = row * GPAP_WAVE_W + lane), and declares it (reqd_work_group_size), so a launch with any
 * other group size is refused instead of mixing rows. A power of two. WAVE_W in
 * cpp/tools/build_kernels.py is the Triton kernels' value. */
#define GPAP_WAVE_W 32

/* The two words of row state the lanes share, in local memory. */
#define GPAP_SH_TAIL 0
#define GPAP_SH_CONFLICT 1

/* One occurrence entry of a wave: the packed-word atomic, then the bitmap atomic and the trail
 * append for a literal it forces. Returns 1 when this lane found a conflict. A program with no
 * atomic for its word (GPAP_WAVE_WORD, above) defines no WAVE kernel, so nothing calls this
 * there: its body then reports a conflict on every entry, never a silent non-atomic update. */
int gpap_wave_entry(__global gpap_word *st_row, __global uint *ab_row, __global int *trail_row,
                    __global const int *occ_cls, volatile __local int *sh, const int o,
                    const uint neg, const int TRAIL_CAP, const int SHIFT, __global int *use,
                    const int STAMP)
{
#ifndef GPAP_WAVE_WORD
    return 1;
#else
    const gpap_word SAT_MASK = ((gpap_word)1 << SHIFT) - 1;
    const gpap_word SUM_MASK = ((gpap_word)1 << (GPAP_WORD_BITS - SHIFT)) - 1;
    const int pay = occ_cls[o];
    int forced = -1;
    if (pay < 0) {                                  /* tagged: a binary entry IS the forced lit */
        forced = pay & 0x7FFFFFFF;
    } else {
        const gpap_word old = GPAP_WORD_SUB(st_row + pay, 1 + ((gpap_word)neg << SHIFT));
        const gpap_word oldsat = old & SAT_MASK;
        if (oldsat == 1) {                          /* this lane emptied the clause */
            gpap_use(use, pay, STAMP);
            return 1;
        }
        if (oldsat == 2)                            /* ... or made it unit */
            forced = (int)(((old >> SHIFT) - neg) & SUM_MASK);
    }
    if (forced >= 0) {
        const uint bit = 1u << (forced & 31);
        const uint oldw = atomic_or((volatile __global uint *)(ab_row + (forced >> 5)), bit);
        if ((oldw & (1u << ((forced ^ 1) & 31))) != 0u) {   /* both polarities pushed */
            gpap_use(use, pay, STAMP);
            return 1;
        }
        if ((oldw & bit) == 0u) {
            gpap_use(use, pay, STAMP);
            const int pos = atomic_inc(sh + GPAP_SH_TAIL);
            if (pos >= TRAIL_CAP) return 1;         /* unreachable: as in gpap_push */
            trail_row[pos] = forced;
        }
    }
    return 0;
#endif
}

/* bcp.py::_bcp_fixpoint_kernel and _bcp_fixpoint_clean_kernel, WAVE = 1 (_wave_propagate and
 * the lanes of _clean_packed): the GPAP_WAVE_W work items of one group propagate one row.
 *
 * A wave pops up to W trail literals and spreads the union of their occurrence segments over
 * the lanes: entry t of the flattened union belongs to lane t mod W, as in the Triton kernel.
 * Both state updates are one atomic whose RETURN VALUE is the detection logic, exactly as
 * there: `atomic_sub` on the packed word (old count 1 = this lane emptied the clause, old
 * count 2 = it made it unit and the forced literal is (old_sum - neg) & SUM_MASK), `atomic_or`
 * on the bitmap word (old bit l = duplicate, old bit l^1 = contradiction).
 *
 * What replaces Triton's warp shuffles:
 *   * the trail's tail and the conflict flag live in local memory (`sh`). A lane appends a
 *     forced literal at `atomic_inc(tail)`, so the trail's order within a wave is whatever the
 *     lanes' race gives; fixpoints are confluent, so no surviving row can tell;
 *   * a wave has two barriers. Before the first, lane j publishes the segment of frontier
 *     literal j (`seg_*`); between them every lane takes its entries of the flattened
 *     frontier; after the second, every lane reads the same tail and conflict flag, so all of
 *     them take the same branch at the top of the loop. That is what makes a barrier inside
 *     the loop legal.
 * A lane that finds a conflict stops; the others finish the wave, on a row whose state is
 * unspecified from then on. Only lane 0 seeds the row and writes its results.
 *
 * `occ_mid` is read by the CLEAN tail only: the propagate reads the binary/long split off the
 * payload's tag bit. */

/* bcp.py::_wave_propagate — the waves of one row, from trail entry `head` (0 on a seeded row;
 * a kept state's depth in the probe kernel) to its fixpoint or a conflict, with the frontier
 * flattened over the lanes as there. Every lane enters straight from a barrier, with the tail
 * and the conflict flag in `sh`, and leaves straight from one. Gives each lane the trail depth,
 * the conflict flag and the entries walked. */
void gpap_wave_propagate(__global gpap_word *st_row, __global uint *ab_row, __global int *trail_row,
                         __global const int *occ_off, __global const int *occ_cls,
                         volatile __local int *sh, __local int *seg_s, __local int *seg_e,
                         __local uint *seg_neg, int head, const int TRAIL_CAP, const int SHIFT,
                         int *tail_out, int *conflicted_out, int *n_ops_out, __global int *use,
                         const int STAMP)
{
    const int W = GPAP_WAVE_W;
    const int lane = (int)get_local_id(0);
    int n_ops = 0, tail = 0, conflicted = 0;
    for (;;) {
        tail = sh[GPAP_SH_TAIL];
        conflicted = sh[GPAP_SH_CONFLICT];
        if (head >= tail || conflicted != 0) break;
        const int f = tail - head < W ? tail - head : W;
        if (lane < f) {                             /* publish frontier literal `lane` */
            const int lit = trail_row[head + lane];
            seg_s[lane] = occ_off[lit];
            seg_e[lane] = occ_off[lit + 1];
            seg_neg[lane] = (uint)(lit ^ 1);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        /* This lane owns entries lane, lane + W, ... of the flattened frontier, and finds each
         * by walking the published segments in local memory. In round r every lane that has
         * an entry is then at the same instruction, so their loads and atomics go out
         * together and a wave costs one memory round trip per round, as in the Triton kernel.
         * Walking the segments one after the other costs one per segment, which was most of
         * this kernel's distance from CUDA (docs/findings/OPENCL_FINDINGS.md §10). */
        int base = 0;                               /* flattened entries before segment j */
        int mine = 0;                               /* this lane found a conflict */
        int j = 0;
        int s = seg_s[0];
        int e = seg_e[0];
        for (int t = lane;; t += W) {
            while (j < f && t >= base + (e - s)) {
                base += e - s;
                ++j;
                if (j < f) {
                    s = seg_s[j];
                    e = seg_e[j];
                }
            }
            if (j >= f) break;                      /* past the last entry: base is the count */
            if (mine == 0)
                mine = gpap_wave_entry(st_row, ab_row, trail_row, occ_cls, sh, s + (t - base),
                                       seg_neg[j], TRAIL_CAP, SHIFT, use, STAMP);
        }
        if (mine != 0) atomic_xchg(sh + GPAP_SH_CONFLICT, 1);
        head += f;
        n_ops += base;                              /* base is now the wave's entry count */
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    }
    if (tail > TRAIL_CAP) tail = TRAIL_CAP;         /* the unreachable overflow, kept in bounds */
    *tail_out = tail;
    *conflicted_out = conflicted;
    *n_ops_out = n_ops;
}

/* bcp.py::_clean_packed on the lanes of a row: lane i owns trail literals i, i + W, ... Two
 * lanes may store the same baseline word to one clause, which is harmless. The walk's size is
 * summed across the lanes first (in seg_s), for the M/8 guard. Contains one barrier. */
void gpap_wave_clean(__global gpap_word *st_row, __global const gpap_word *init,
                     __global const int *trail_row, __global const int *occ_off,
                     __global const int *occ_mid, __global const int *occ_cls,
                     __local int *seg_s, const int tail, const long M)
{
    const int W = GPAP_WAVE_W;
    const int lane = (int)get_local_id(0);
    int total = 0;
    for (int t = lane; t < tail; t += W) {
        const int lit = trail_row[t];
        total += occ_off[lit + 1] - occ_mid[lit];
    }
    seg_s[lane] = total;
    barrier(CLK_LOCAL_MEM_FENCE);
    long walk = 0;
    for (int j = 0; j < W; ++j) walk += seg_s[j];
    if (walk > M / 8) {
        for (long j = lane; j < M; j += W) st_row[j] = init[j];
    } else {
        for (int t = lane; t < tail; t += W) {
            const int lit = trail_row[t];
            const int end = occ_off[lit + 1];
            for (int o = occ_mid[lit]; o < end; ++o) {
                const int c = occ_cls[o];
                st_row[c] = init[c];
            }
        }
    }
}

/* One WAVE row of the fixpoint kernels: lane 0 seeds it, the lanes propagate it, lane 0 writes
 * its results, and with CLEAN the lanes restore its packed words. */
void gpap_wave_row(__global const long *prm, const gpap_rows *st, const gpap_rows *ab,
                   __global char *active, __global char *conflict, __global const int *dec,
                   __global const int *occ_off, __global const int *occ_mid,
                   __global const int *occ_cls, __global const gpap_word *init,
                   const gpap_rows *trail, __global int *nprops, __global int *nops,
                   __global int *ndecs, volatile __local int *sh, __local int *seg_s,
                   __local int *seg_e, __local uint *seg_neg, const int SHIFT, const int CLEAN)
{
    const int W = GPAP_WAVE_W;
    const int lane = (int)get_local_id(0);
    const long k = (long)get_global_id(0) / W;
    /* Both early returns are taken by a whole group or by none: every lane reads active[k]
     * before the seed barrier, and lane 0 writes it only after that barrier. */
    if (k >= prm[GPAP_PRM_N0]) return;
    const long M = prm[GPAP_PRM_ARG + 0];
    const long NW = prm[GPAP_PRM_ARG + 1];
    const int B = (int)prm[GPAP_PRM_ARG + 2];
    const int TRAIL_CAP = (int)prm[GPAP_PRM_ARG + 3];
    if (active[k] == 0) return;
    __global gpap_word *st_row = gpap_word_row(st, k, M);
    __global uint *ab_row = gpap_row(ab, k, NW);
    __global int *trail_row = (__global int *)gpap_row(trail, k, TRAIL_CAP);

    int decided = 0;
    if (lane == 0) {
        gpap_trail t;
        gpap_seed(ab_row, trail_row, dec, k, B, &t);
        sh[GPAP_SH_TAIL] = t.tail;
        sh[GPAP_SH_CONFLICT] = t.conflict;
        decided = t.tail;                           /* seeds assigned so far ARE the decisions */
    }
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);

    int tail = 0, conflicted = 0, n_ops = 0;
    gpap_wave_propagate(st_row, ab_row, trail_row, occ_off, occ_cls, sh, seg_s, seg_e, seg_neg,
                        0, TRAIL_CAP, SHIFT, &tail, &conflicted, &n_ops, 0, 0);
    if (lane == 0)
        gpap_row_results(k, active, conflict, nprops, nops, ndecs, tail, conflicted, n_ops,
                         decided);

    if (CLEAN)
        gpap_wave_clean(st_row, init, trail_row, occ_off, occ_mid, occ_cls, seg_s, tail, M);
}

/* The row state of a fixpoint or queue kernel: its row buffers st, ab and trail, in that order
 * (prm[3], prm[4], prm[5]). */
#define GPAP_STATE_ROWS                                                                       \
    const gpap_rows st = GPAP_ROW_SET(st, 0);                                                \
    const gpap_rows ab = GPAP_ROW_SET(ab, 1);                                                \
    const gpap_rows trail = GPAP_ROW_SET(trail, 2);

/* The kernels. Extent: (K). Scalars: M, NW, B, TRAIL_CAP, SHIFT. A CLEAN kernel takes `init`, the
 * (M,) baseline row its tail restores, after occ_cls. */
#define GPAP_FIXPOINT_KERNEL(NAME, SHIFT)                                                     \
    __kernel void NAME(__global const long *prm, GPAP_ROW_PARAMS(st), GPAP_ROW_PARAMS(ab),   \
                       __global char *active, __global char *conflict,                       \
                       __global const int *dec, __global const int *occ_off,                 \
                       __global const int *occ_mid, __global const int *occ_cls,             \
                       GPAP_ROW_PARAMS(trail), __global int *nprops, __global int *nops,     \
                       __global int *ndecs)                                                  \
    {                                                                                         \
        GPAP_STATE_ROWS                                                                       \
        gpap_scalar_row(prm, &st, &ab, active, conflict, dec, occ_off, occ_mid, occ_cls,     \
                        (__global const gpap_word *)0, &trail, nprops, nops, ndecs, SHIFT, 0);    \
    }

#define GPAP_FIXPOINT_CLEAN_KERNEL(NAME, SHIFT)                                               \
    __kernel void NAME(__global const long *prm, GPAP_ROW_PARAMS(st), GPAP_ROW_PARAMS(ab),   \
                       __global char *active, __global char *conflict,                       \
                       __global const int *dec, __global const int *occ_off,                 \
                       __global const int *occ_mid, __global const int *occ_cls,             \
                       __global const gpap_word *init, GPAP_ROW_PARAMS(trail),                    \
                       __global int *nprops, __global int *nops, __global int *ndecs)        \
    {                                                                                         \
        GPAP_STATE_ROWS                                                                       \
        gpap_scalar_row(prm, &st, &ab, active, conflict, dec, occ_off, occ_mid, occ_cls,     \
                        init, &trail, nprops, nops, ndecs, SHIFT, 1);                        \
    }

/* Local memory must be declared in the kernel function itself. */
#define GPAP_WAVE_LOCALS                                                                      \
    volatile __local int sh[GPAP_SH_CONFLICT + 1];                                            \
    __local int seg_s[GPAP_WAVE_W];                                                           \
    __local int seg_e[GPAP_WAVE_W];                                                           \
    __local uint seg_neg[GPAP_WAVE_W];

#define GPAP_WAVE_GROUP __attribute__((reqd_work_group_size(GPAP_WAVE_W, 1, 1)))

#define GPAP_WAVE_KERNEL(NAME, SHIFT)                                                         \
    __kernel GPAP_WAVE_GROUP                                                                  \
    void NAME(__global const long *prm, GPAP_ROW_PARAMS(st), GPAP_ROW_PARAMS(ab),            \
                       __global char *active, __global char *conflict,                       \
                       __global const int *dec, __global const int *occ_off,                 \
                       __global const int *occ_mid, __global const int *occ_cls,             \
                       GPAP_ROW_PARAMS(trail), __global int *nprops, __global int *nops,     \
                       __global int *ndecs)                                                  \
    {                                                                                         \
        GPAP_WAVE_LOCALS                                                                      \
        GPAP_STATE_ROWS                                                                       \
        gpap_wave_row(prm, &st, &ab, active, conflict, dec, occ_off, occ_mid, occ_cls,       \
                      (__global const gpap_word *)0, &trail, nprops, nops, ndecs, sh, seg_s,      \
                      seg_e, seg_neg, SHIFT, 0);                                             \
    }

#define GPAP_WAVE_CLEAN_KERNEL(NAME, SHIFT)                                                   \
    __kernel GPAP_WAVE_GROUP                                                                  \
    void NAME(__global const long *prm, GPAP_ROW_PARAMS(st), GPAP_ROW_PARAMS(ab),            \
                       __global char *active, __global char *conflict,                       \
                       __global const int *dec, __global const int *occ_off,                 \
                       __global const int *occ_mid, __global const int *occ_cls,             \
                       __global const gpap_word *init, GPAP_ROW_PARAMS(trail),                    \
                       __global int *nprops, __global int *nops, __global int *ndecs)        \
    {                                                                                         \
        GPAP_WAVE_LOCALS                                                                      \
        GPAP_STATE_ROWS                                                                       \
        gpap_wave_row(prm, &st, &ab, active, conflict, dec, occ_off, occ_mid, occ_cls,       \
                      init, &trail, nprops, nops, ndecs, sh, seg_s, seg_e, seg_neg, SHIFT,   \
                      1);                                                                    \
    }

GPAP_FIXPOINT_KERNEL(GPAP_KEY(fixpoint, _w0), GPAP_SPLIT(prm, 4))
GPAP_FIXPOINT_CLEAN_KERNEL(GPAP_KEY(fixpoint_clean, _w0), GPAP_SPLIT(prm, 4))
#ifdef GPAP_WAVE_WORD
GPAP_WAVE_KERNEL(GPAP_KEY(fixpoint, _w1), GPAP_SPLIT(prm, 4))
GPAP_WAVE_CLEAN_KERNEL(GPAP_KEY(fixpoint_clean, _w1), GPAP_SPLIT(prm, 4))
#endif

/* ------------------------------------------------------------------ the device clock */

/* bcp.py::_clock and _claim (issue 94). The plug picks the clock when it compiles this file:
 *   GPAP_CLOCK_PTX  NVIDIA's `%globaltimer` (nanoseconds), through inline PTX;
 *   otherwise       no clock: a claim is a bare atomic_inc and the "clock" kernel is not
 *                   compiled, so the plug lists no clock and the host never writes a deadline.
 * Only a clock whose rate is stated (issue 100): cl_khr_kernel_clock leaves its rate to the
 * device, so it is not one. A scalar row is one work item and a WAVE row's claim is lane 0's,
 * so a row decides on one reading with no reduction (Triton reduces it over a warp's lanes). */
#if defined(GPAP_CLOCK_PTX)
#define GPAP_HAS_CLOCK 1
long gpap_now(void)
{
    ulong t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return (long)t;
}
#endif

/* bcp.py::_claim: a queued row's next job, or INT_MAX when the row stops. `next` is the
 * launch's header: int [0] the next job, [1] `start`, the launch's first job, and at bytes 8..15
 * a long deadline on the device clock, none at 0 or below, which every row reads once. Past
 * the deadline a row may take only the launch's first job, by a compare-and-swap that one row
 * alone can win, so a launch finishes at least one job, and the jobs it finished are
 * [start, min(counter, n_jobs)). A plain build (STOP 0, issue 99) reads no header and passes
 * no deadline, so its claims fold to the bare atomic_inc they were before the stop. */
int gpap_claim(volatile __global int *next, const int start, const long deadline)
{
#ifdef GPAP_HAS_CLOCK
    if (deadline > 0 && gpap_now() >= deadline)
        return atomic_cmpxchg(next, start, start + 1) == start ? start : INT_MAX;
#endif
    return atomic_inc(next);
}

#if defined(GPAP_HAS_CLOCK) && !defined(GPAP_WORD64)
/* bcp.py::_bcp_clock_kernel: a stamp of the device clock at long index 1 of a queued call's
 * counter buffer, bytes 8..15, where the host reads it back. Extent: (1). */
__kernel void gpap_clock(__global const long *prm, __global long *next)
{
    if ((long)get_global_id(0) >= prm[GPAP_PRM_N0]) return;
    next[1] = gpap_now();
}
#endif

/* ------------------------------------------------------------------ the queue */

/* bcp.py::_clean_bitmap, the entries `first`, `first + step`, ... of the trail: rewrite the
 * bitmap words a job can have set back to the baseline `ab_init`. A bit set during a job is a
 * literal on its trail or the negation of one, and the two share a word, so the trail's words
 * cover them. A job that assigned more literals than the bitmap has words copies the row. */
void gpap_clean_bitmap(__global uint *ab_row, __global const uint *ab_init,
                       __global const int *trail_row, const int tail, const long NW,
                       const int first, const int step)
{
    if ((long)tail >= NW) {
        for (long j = first; j < NW; j += step) ab_row[j] = ab_init[j];
        return;
    }
    for (int t = first; t < tail; t += step) {
        const int w = trail_row[t] >> 5;
        ab_row[w] = ab_init[w];
    }
}

/* bcp.py::_restore_row on one work item: put a row back at the baseline from its trail, its
 * packed words and its bitmap words. */
void gpap_restore_row(__global gpap_word *st_row, __global uint *ab_row, __global const gpap_word *init,
                      __global const uint *ab_init, __global const int *trail_row,
                      __global const int *occ_off, __global const int *occ_mid,
                      __global const int *occ_cls, const int tail, const long M, const long NW)
{
    gpap_clean_packed(st_row, init, trail_row, occ_off, occ_mid, occ_cls, tail, M);
    gpap_clean_bitmap(ab_row, ab_init, trail_row, tail, NW, 0, 1);
}

/* bcp.py::_restore_row on the lanes of a row: the two restores, and the barrier that orders
 * their stores before the next loads of the same words. Every lane calls it: two barriers. */
void gpap_wave_restore(__global gpap_word *st_row, __global uint *ab_row, __global const gpap_word *init,
                       __global const uint *ab_init, __global const int *trail_row,
                       __global const int *occ_off, __global const int *occ_mid,
                       __global const int *occ_cls, __local int *seg_s, const int tail,
                       const long M, const long NW)
{
    gpap_wave_clean(st_row, init, trail_row, occ_off, occ_mid, occ_cls, seg_s, tail, M);
    gpap_clean_bitmap(ab_row, ab_init, trail_row, tail, NW, (int)get_local_id(0), GPAP_WAVE_W);
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
}

/* bcp.py::_bcp_queue_kernel, WAVE = 0: one work item per row. The row takes the next job from
 * the shared counter (gpap_claim), seeds and propagates it, writes the job's flag and implied
 * count, restores the packed words and the bitmap words it touched, and takes another, until
 * the jobs run out or the launch's deadline passes. Every row is at the baseline before and
 * after.
 * Extent: (rows). Scalars: M, NW, B, TRAIL_CAP, N_JOBS, SHIFT. */
void gpap_queue_scalar_row(__global const long *prm, const gpap_rows *st, const gpap_rows *ab,
                           __global const int *dec, __global const int *occ_off,
                           __global const int *occ_mid, __global const int *occ_cls,
                           __global const gpap_word *init, __global const uint *ab_init,
                           const gpap_rows *trail, volatile __global int *next,
                           __global char *conf, __global int *impl, __global long *rowsum,
                           const int SHIFT, const int STOP)
{
    const long k = (long)get_global_id(0);
    if (k >= prm[GPAP_PRM_N0]) return;
    const long M = prm[GPAP_PRM_ARG + 0];
    const long NW = prm[GPAP_PRM_ARG + 1];
    const int B = (int)prm[GPAP_PRM_ARG + 2];
    const int TRAIL_CAP = (int)prm[GPAP_PRM_ARG + 3];
    const int n_jobs = (int)prm[GPAP_PRM_ARG + 4];
    __global gpap_word *st_row = gpap_word_row(st, k, M);
    __global uint *ab_row = gpap_row(ab, k, NW);
    __global int *trail_row = (__global int *)gpap_row(trail, k, TRAIL_CAP);

    const int start = STOP ? next[1] : 0;
    const long deadline = STOP ? ((volatile __global long *)next)[1] : 0;

    long sum_ops = 0, sum_props = 0, sum_decs = 0;
    for (;;) {
        const int job = gpap_claim(next, start, deadline);
        if (job >= n_jobs) break;
        gpap_trail t;
        gpap_seed(ab_row, trail_row, dec, (long)job, B, &t);
        const int decided = t.tail;                 /* the literals assigned ARE the decisions */
        gpap_propagate(st_row, ab_row, trail_row, occ_off, occ_mid, occ_cls, &t, TRAIL_CAP, SHIFT,
                       0, 0);
        conf[job] = (char)(t.conflict != 0);
        impl[job] = t.tail - decided;
        sum_ops += t.nops;
        sum_props += t.tail;
        sum_decs += decided;
        gpap_restore_row(st_row, ab_row, init, ab_init, trail_row, occ_off, occ_mid, occ_cls,
                         t.tail, M, NW);
    }
    rowsum[k * 3] = sum_ops;
    rowsum[k * 3 + 1] = sum_props;
    rowsum[k * 3 + 2] = sum_decs;
}

/* bcp.py::_bcp_queue_kernel, WAVE = 1: a work group of GPAP_WAVE_W lanes per row. Lane 0 takes
 * the job and seeds it while the others wait at the barrier; the lanes propagate it and
 * restore what it touched, and the restore's last barrier closes the job. The job index
 * travels in `sh`, so every lane leaves the loop on the same pass. */
#define GPAP_SH_JOB 2

void gpap_queue_wave_row(__global const long *prm, const gpap_rows *st, const gpap_rows *ab,
                         __global const int *dec, __global const int *occ_off,
                         __global const int *occ_mid, __global const int *occ_cls,
                         __global const gpap_word *init, __global const uint *ab_init,
                         const gpap_rows *trail, volatile __global int *next,
                         __global char *conf, __global int *impl, __global long *rowsum,
                         volatile __local int *sh, __local int *seg_s, __local int *seg_e,
                         __local uint *seg_neg, const int SHIFT, const int STOP)
{
    const int W = GPAP_WAVE_W;
    const int lane = (int)get_local_id(0);
    const long k = (long)get_global_id(0) / W;
    if (k >= prm[GPAP_PRM_N0]) return;              /* a whole group, or none of it */
    const long M = prm[GPAP_PRM_ARG + 0];
    const long NW = prm[GPAP_PRM_ARG + 1];
    const int B = (int)prm[GPAP_PRM_ARG + 2];
    const int TRAIL_CAP = (int)prm[GPAP_PRM_ARG + 3];
    const int n_jobs = (int)prm[GPAP_PRM_ARG + 4];
    __global gpap_word *st_row = gpap_word_row(st, k, M);
    __global uint *ab_row = gpap_row(ab, k, NW);
    __global int *trail_row = (__global int *)gpap_row(trail, k, TRAIL_CAP);

    const int start = STOP ? next[1] : 0;
    const long deadline = STOP ? ((volatile __global long *)next)[1] : 0;

    long sum_ops = 0, sum_props = 0, sum_decs = 0;  /* lane 0's */
    int decided = 0;
    for (;;) {
        if (lane == 0) {
            const int taken = gpap_claim(next, start, deadline);
            if (taken < n_jobs) {
                gpap_trail t;
                gpap_seed(ab_row, trail_row, dec, (long)taken, B, &t);
                sh[GPAP_SH_JOB] = taken;
                sh[GPAP_SH_TAIL] = t.tail;
                sh[GPAP_SH_CONFLICT] = t.conflict;
                decided = t.tail;
            } else {
                sh[GPAP_SH_JOB] = -1;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
        const int job = sh[GPAP_SH_JOB];
        if (job < 0) break;

        int tail = 0, conflicted = 0, n_ops = 0;
        gpap_wave_propagate(st_row, ab_row, trail_row, occ_off, occ_cls, sh, seg_s, seg_e,
                            seg_neg, 0, TRAIL_CAP, SHIFT, &tail, &conflicted, &n_ops, 0, 0);
        if (lane == 0) {
            conf[job] = (char)(conflicted != 0);
            impl[job] = tail - decided;
            sum_ops += n_ops;
            sum_props += tail;
            sum_decs += decided;
        }
        gpap_wave_restore(st_row, ab_row, init, ab_init, trail_row, occ_off, occ_mid, occ_cls,
                          seg_s, tail, M, NW);
    }
    if (lane == 0) {
        rowsum[k * 3] = sum_ops;
        rowsum[k * 3 + 1] = sum_props;
        rowsum[k * 3 + 2] = sum_decs;
    }
}

#define GPAP_QUEUE_KERNEL(NAME, SHIFT, STOP)                                                  \
    __kernel void NAME(__global const long *prm, GPAP_ROW_PARAMS(st), GPAP_ROW_PARAMS(ab),   \
                       __global const int *dec, __global const int *occ_off,                 \
                       __global const int *occ_mid, __global const int *occ_cls,             \
                       __global const gpap_word *init, __global const uint *ab_init,              \
                       GPAP_ROW_PARAMS(trail), __global int *next, __global char *conf,      \
                       __global int *impl, __global long *rowsum)                            \
    {                                                                                         \
        GPAP_STATE_ROWS                                                                       \
        gpap_queue_scalar_row(prm, &st, &ab, dec, occ_off, occ_mid, occ_cls, init, ab_init,  \
                              &trail, (volatile __global int *)next, conf, impl, rowsum,     \
                              SHIFT, STOP);                                                  \
    }

#define GPAP_QUEUE_WAVE_KERNEL(NAME, SHIFT, STOP)                                             \
    __kernel GPAP_WAVE_GROUP                                                                  \
    void NAME(__global const long *prm, GPAP_ROW_PARAMS(st), GPAP_ROW_PARAMS(ab),            \
                       __global const int *dec, __global const int *occ_off,                 \
                       __global const int *occ_mid, __global const int *occ_cls,             \
                       __global const gpap_word *init, __global const uint *ab_init,              \
                       GPAP_ROW_PARAMS(trail), __global int *next, __global char *conf,      \
                       __global int *impl, __global long *rowsum)                            \
    {                                                                                         \
        volatile __local int sh[GPAP_SH_JOB + 1];                                             \
        __local int seg_s[GPAP_WAVE_W];                                                       \
        __local int seg_e[GPAP_WAVE_W];                                                       \
        __local uint seg_neg[GPAP_WAVE_W];                                                    \
        GPAP_STATE_ROWS                                                                       \
        gpap_queue_wave_row(prm, &st, &ab, dec, occ_off, occ_mid, occ_cls, init, ab_init,    \
                            &trail, (volatile __global int *)next, conf, impl, rowsum, sh,   \
                            seg_s, seg_e, seg_neg, SHIFT, STOP);                             \
    }

/* Each in two builds, as bcp.py's (_claim): the plain one for a launch with no deadline, whose
 * claims fold to a bare atomic_inc, and, where the device has a clock, the one that stops. */
GPAP_QUEUE_KERNEL(GPAP_KEY(queue, _w0), GPAP_SPLIT(prm, 5), 0)
#ifdef GPAP_WAVE_WORD
GPAP_QUEUE_WAVE_KERNEL(GPAP_KEY(queue, _w1), GPAP_SPLIT(prm, 5), 0)
#endif
#ifdef GPAP_HAS_CLOCK
GPAP_QUEUE_KERNEL(GPAP_KEY(queue_stop, _w0), GPAP_SPLIT(prm, 5), 1)
#ifdef GPAP_WAVE_WORD
GPAP_QUEUE_WAVE_KERNEL(GPAP_KEY(queue_stop, _w1), GPAP_SPLIT(prm, 5), 1)
#endif
#endif

/* ------------------------------------------------------------------ the fixpoint's probes */

/* bcp.py::_bcp_probe_kernel: width-1 probes for the failed-literal fixpoint
 * (cpp/src/fixpoint.cpp), N_JOBS literals over the rows, one launch, each literal's verdict
 * exact: 1 = it fails from the baseline, 0 = it does not, shown by a propagation, 2 = it does
 * not, shown by a mark. Why MARKS and KEPT STATES change no verdict is that docstring's; here
 * they run as there, with the same budget rule and constants:
 *   * marks[lit] == VER: the literal was true in a state that did not conflict. A row stamps
 *     every literal a probe added to its trail once the probe ends without a conflict, and
 *     answers a marked literal without a propagation. Rows race for the marks, through atomics
 *     (gpap_mark_is, gpap_mark_stamp): a read that comes before another row's stamp probes a
 *     literal that could have been answered, and a stamp only ever writes VER, so a race
 *     costs time, never a verdict.
 *   * a row keeps the state of its last probe (its trail, propagated to `head`) and sets the
 *     next literal on top of it, for as many probes as its budget allows; a conflict there is
 *     probed again from the baseline, and a literal whose negation the state holds is set only
 *     after a restore. Rows below KEEP_FROM probe from the baseline every time.
 * Every row is at the baseline when the launch ends.
 * Extent: (rows). Scalars: M, NW, TRAIL_CAP, N_JOBS, VER, KEEP_FROM, SHIFT. */

/* A literal's mark, read and stamped as atomics (the header says why). A stamp only ever raises
 * a word to VER, the call's newest version, so it needs no read first. */
int gpap_mark_is(__global int *marks, const int lit, const int VER)
{
    return atomic_or((volatile __global int *)(marks + lit), 0) == VER;
}

void gpap_mark_stamp(__global int *marks, const int lit, const int VER)
{
    atomic_max((volatile __global int *)(marks + lit), VER);
}

/* The budget of a row's states, as _bcp_probe_kernel keeps it: a state that took its whole
 * budget doubles it (after `wait` such states, once a conflict set it back), and a conflict
 * on a kept state sets it back to one and doubles the wait. */
typedef struct {
    int budget, penalty, wait;
} gpap_budget;

void gpap_budget_spent(gpap_budget *b, const int keeps)
{
    if (!keeps) return;
    if (b->wait > 0)
        b->wait -= 1;
    else
        b->budget = b->budget * 2 < (1 << 24) ? b->budget * 2 : (1 << 24);
}

void gpap_budget_clash(gpap_budget *b)
{
    b->budget = 1;
    b->penalty = b->penalty * 2 > 8 ? b->penalty * 2 : 8;
    if (b->penalty > (1 << 20)) b->penalty = 1 << 20;
    b->wait = b->penalty;
}

/* WAVE = 0: one work item per row. */
void gpap_probe_scalar_row(__global const long *prm, const gpap_rows *st, const gpap_rows *ab,
                           __global const int *lits, __global const int *occ_off,
                           __global const int *occ_mid, __global const int *occ_cls,
                           __global const gpap_word *init, __global const uint *ab_init,
                           const gpap_rows *trail, volatile __global int *next,
                           __global char *verdict, __global long *rowsum, __global int *marks,
                           const int SHIFT, const int STOP)
{
    const long k = (long)get_global_id(0);
    if (k >= prm[GPAP_PRM_N0]) return;
    const long M = prm[GPAP_PRM_ARG + 0];
    const long NW = prm[GPAP_PRM_ARG + 1];
    const int TRAIL_CAP = (int)prm[GPAP_PRM_ARG + 2];
    const int n_jobs = (int)prm[GPAP_PRM_ARG + 3];
    const int VER = (int)prm[GPAP_PRM_ARG + 4];
    const int keeps = k >= prm[GPAP_PRM_ARG + 5];   /* KEEP_FROM */
    __global gpap_word *st_row = gpap_word_row(st, k, M);
    __global uint *ab_row = gpap_row(ab, k, NW);
    __global int *trail_row = (__global int *)gpap_row(trail, k, TRAIL_CAP);

    long sum_ops = 0, sum_props = 0, sum_run = 0;
    gpap_trail t = {0, 0, 0, 0};                    /* the kept state: its trail and head */
    int taken = 0;                                  /* probes on it; 0 = at the baseline */
    gpap_budget b = {1, 0, 0};
    const int start = STOP ? next[1] : 0;
    const long deadline = STOP ? ((volatile __global long *)next)[1] : 0;
    for (;;) {
        const int job = gpap_claim(next, start, deadline);
        if (job >= n_jobs) break;
        const int lit = lits[job];
        if (gpap_mark_is(marks, lit, VER)) {
            verdict[job] = 2;
            continue;
        }
        const int spent = taken >= b.budget;
        if (taken > 0 && (spent || (ab_row[lit >> 5] & (1u << ((lit ^ 1) & 31))) != 0u)) {
            /* The state took its budget, or holds the literal's negation: back to the
             * baseline, where the literal is free. */
            if (spent) gpap_budget_spent(&b, keeps);
            sum_props += t.tail;
            gpap_restore_row(st_row, ab_row, init, ab_init, trail_row, occ_off, occ_mid, occ_cls,
                             t.tail, M, NW);
            t.head = t.tail = 0;
            taken = 0;
        }
        int fails = 0, base = 0;
        for (;;) {               /* twice at most: a conflict on a kept state, then the baseline */
            base = t.tail;
            const uint w = ab_row[lit >> 5];
            if ((w & (1u << (lit & 31))) == 0u) {   /* else the kept state already holds it */
                ab_row[lit >> 5] = w | (1u << (lit & 31));
                trail_row[t.tail] = lit;
                t.tail += 1;
            }
            t.conflict = 0;
            t.nops = 0;
            gpap_propagate(st_row, ab_row, trail_row, occ_off, occ_mid, occ_cls, &t, TRAIL_CAP,
                           SHIFT, 0, 0);
            sum_ops += t.nops;
            if (t.conflict == 0) break;
            const int on_state = taken;
            sum_props += t.tail;
            gpap_restore_row(st_row, ab_row, init, ab_init, trail_row, occ_off, occ_mid, occ_cls,
                             t.tail, M, NW);
            t.head = t.tail = 0;
            taken = 0;
            if (on_state == 0) {                    /* from the baseline: the literal's own */
                fails = 1;
                break;
            }
            gpap_budget_clash(&b);
        }
        sum_run += 1;
        if (fails == 0) {        /* what this probe added cannot fail either: stamp each */
            for (int i = base; i < t.tail; ++i) gpap_mark_stamp(marks, trail_row[i], VER);
            taken += 1;
        }
        verdict[job] = (char)fails;
    }
    if (t.tail > 0) {                               /* the last state: back to the baseline */
        sum_props += t.tail;
        gpap_restore_row(st_row, ab_row, init, ab_init, trail_row, occ_off, occ_mid, occ_cls,
                         t.tail, M, NW);
    }
    rowsum[k * 3] = sum_ops;
    rowsum[k * 3 + 1] = sum_props;
    rowsum[k * 3 + 2] = sum_run;
}

/* WAVE = 1: a work group of GPAP_WAVE_W lanes per row. Lane 0 takes the job, reads its mark and
 * whether the kept state holds its negation, and hands both to the lanes in `sh`; it sets the
 * literal and the lanes propagate it. Every lane keeps the state and its budget alike, from
 * what they all read after a barrier, so they take every branch together. A barrier closes
 * each job, so lane 0 writes the next one's words only once every lane has read this one's. */
#define GPAP_SH_FLAG 3            /* 1 = the job's literal is marked, 2 = the state holds ~lit */

void gpap_probe_wave_row(__global const long *prm, const gpap_rows *st, const gpap_rows *ab,
                         __global const int *lits, __global const int *occ_off,
                         __global const int *occ_mid, __global const int *occ_cls,
                         __global const gpap_word *init, __global const uint *ab_init,
                         const gpap_rows *trail, volatile __global int *next,
                         __global char *verdict, __global long *rowsum, __global int *marks,
                         volatile __local int *sh, __local int *seg_s, __local int *seg_e,
                         __local uint *seg_neg, const int SHIFT, const int STOP)
{
    const int W = GPAP_WAVE_W;
    const int lane = (int)get_local_id(0);
    const long k = (long)get_global_id(0) / W;
    if (k >= prm[GPAP_PRM_N0]) return;              /* a whole group, or none of it */
    const long M = prm[GPAP_PRM_ARG + 0];
    const long NW = prm[GPAP_PRM_ARG + 1];
    const int TRAIL_CAP = (int)prm[GPAP_PRM_ARG + 2];
    const int n_jobs = (int)prm[GPAP_PRM_ARG + 3];
    const int VER = (int)prm[GPAP_PRM_ARG + 4];
    const int keeps = k >= prm[GPAP_PRM_ARG + 5];   /* KEEP_FROM */
    __global gpap_word *st_row = gpap_word_row(st, k, M);
    __global uint *ab_row = gpap_row(ab, k, NW);
    __global int *trail_row = (__global int *)gpap_row(trail, k, TRAIL_CAP);

    long sum_ops = 0, sum_props = 0, sum_run = 0;  /* lane 0's */
    int head = 0, tail = 0, taken = 0;              /* the kept state, alike in every lane */
    gpap_budget b = {1, 0, 0};
    const int start = STOP ? next[1] : 0;
    const long deadline = STOP ? ((volatile __global long *)next)[1] : 0;
    for (;;) {
        if (lane == 0) {
            const int job = gpap_claim(next, start, deadline);
            int flag = 0;
            if (job < n_jobs) {
                const int lit = lits[job];
                if (gpap_mark_is(marks, lit, VER))
                    flag = 1;
                else if ((ab_row[lit >> 5] & (1u << ((lit ^ 1) & 31))) != 0u)
                    flag = 2;
            }
            sh[GPAP_SH_JOB] = job < n_jobs ? job : -1;
            sh[GPAP_SH_FLAG] = flag;
        }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
        const int job = sh[GPAP_SH_JOB];
        const int flag = sh[GPAP_SH_FLAG];
        if (job < 0) break;
        if (flag == 1) {
            if (lane == 0) verdict[job] = 2;
        } else {
            const int lit = lits[job];
            const int spent = taken >= b.budget;
            if (taken > 0 && (spent || flag == 2)) {
                if (spent) gpap_budget_spent(&b, keeps);
                if (lane == 0) sum_props += tail;
                gpap_wave_restore(st_row, ab_row, init, ab_init, trail_row, occ_off, occ_mid,
                                  occ_cls, seg_s, tail, M, NW);
                head = tail = 0;
                taken = 0;
            }
            int fails = 0, base = 0;
            for (;;) {           /* twice at most: a conflict on a kept state, then the baseline */
                base = tail;
                if (lane == 0) {
                    const uint w = ab_row[lit >> 5];
                    int top = tail;
                    if ((w & (1u << (lit & 31))) == 0u) {   /* else the state already holds it */
                        ab_row[lit >> 5] = w | (1u << (lit & 31));
                        trail_row[top] = lit;
                        top += 1;
                    }
                    sh[GPAP_SH_TAIL] = top;
                    sh[GPAP_SH_CONFLICT] = 0;
                }
                barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
                int conflicted = 0, n_ops = 0;
                gpap_wave_propagate(st_row, ab_row, trail_row, occ_off, occ_cls, sh, seg_s, seg_e,
                                    seg_neg, head, TRAIL_CAP, SHIFT, &tail, &conflicted, &n_ops,
                                    0, 0);
                if (lane == 0) sum_ops += n_ops;
                head = tail;
                if (conflicted == 0) break;
                const int on_state = taken;
                if (lane == 0) sum_props += tail;
                gpap_wave_restore(st_row, ab_row, init, ab_init, trail_row, occ_off, occ_mid,
                                  occ_cls, seg_s, tail, M, NW);
                head = tail = 0;
                taken = 0;
                if (on_state == 0) {                /* from the baseline: the literal's own */
                    fails = 1;
                    break;
                }
                gpap_budget_clash(&b);
            }
            if (lane == 0) {
                sum_run += 1;
                verdict[job] = (char)fails;
            }
            if (fails == 0) {    /* what this probe added cannot fail either: stamp each */
                for (int i = base + lane; i < tail; i += W)
                    gpap_mark_stamp(marks, trail_row[i], VER);
                taken += 1;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    }
    if (tail > 0) {                                 /* the last state: back to the baseline */
        if (lane == 0) sum_props += tail;
        gpap_wave_restore(st_row, ab_row, init, ab_init, trail_row, occ_off, occ_mid, occ_cls,
                          seg_s, tail, M, NW);
    }
    if (lane == 0) {
        rowsum[k * 3] = sum_ops;
        rowsum[k * 3 + 1] = sum_props;
        rowsum[k * 3 + 2] = sum_run;
    }
}

#define GPAP_PROBE_KERNEL(NAME, SHIFT, STOP)                                                  \
    __kernel void NAME(__global const long *prm, GPAP_ROW_PARAMS(st), GPAP_ROW_PARAMS(ab),   \
                       __global const int *lits, __global const int *occ_off,                \
                       __global const int *occ_mid, __global const int *occ_cls,             \
                       __global const gpap_word *init, __global const uint *ab_init,              \
                       GPAP_ROW_PARAMS(trail), __global int *next, __global char *verdict,   \
                       __global long *rowsum, __global int *marks)                           \
    {                                                                                         \
        GPAP_STATE_ROWS                                                                       \
        gpap_probe_scalar_row(prm, &st, &ab, lits, occ_off, occ_mid, occ_cls, init, ab_init, \
                              &trail, (volatile __global int *)next, verdict, rowsum, marks, \
                              SHIFT, STOP);                                                  \
    }

#define GPAP_PROBE_WAVE_KERNEL(NAME, SHIFT, STOP)                                             \
    __kernel GPAP_WAVE_GROUP                                                                  \
    void NAME(__global const long *prm, GPAP_ROW_PARAMS(st), GPAP_ROW_PARAMS(ab),            \
                       __global const int *lits, __global const int *occ_off,                \
                       __global const int *occ_mid, __global const int *occ_cls,             \
                       __global const gpap_word *init, __global const uint *ab_init,              \
                       GPAP_ROW_PARAMS(trail), __global int *next, __global char *verdict,   \
                       __global long *rowsum, __global int *marks)                           \
    {                                                                                         \
        volatile __local int sh[GPAP_SH_FLAG + 1];                                            \
        __local int seg_s[GPAP_WAVE_W];                                                       \
        __local int seg_e[GPAP_WAVE_W];                                                       \
        __local uint seg_neg[GPAP_WAVE_W];                                                    \
        GPAP_STATE_ROWS                                                                       \
        gpap_probe_wave_row(prm, &st, &ab, lits, occ_off, occ_mid, occ_cls, init, ab_init,   \
                            &trail, (volatile __global int *)next, verdict, rowsum, marks,   \
                            sh, seg_s, seg_e, seg_neg, SHIFT, STOP);                         \
    }

GPAP_PROBE_KERNEL(GPAP_KEY(probe, _w0), GPAP_SPLIT(prm, 6), 0)
#ifdef GPAP_WAVE_WORD
GPAP_PROBE_WAVE_KERNEL(GPAP_KEY(probe, _w1), GPAP_SPLIT(prm, 6), 0)
#endif
#ifdef GPAP_HAS_CLOCK
GPAP_PROBE_KERNEL(GPAP_KEY(probe_stop, _w0), GPAP_SPLIT(prm, 6), 1)
#ifdef GPAP_WAVE_WORD
GPAP_PROBE_WAVE_KERNEL(GPAP_KEY(probe_stop, _w1), GPAP_SPLIT(prm, 6), 1)
#endif
#endif

/* bcp.py::_bcp_rebase_kernel: after a fold (QueuedCall::fold) move row k from the old baseline
 * to the new one, `init` and `ab_init`, by the queue's restore run with the fold's trail: the
 * packed words in its literals' long occurrence lists and the bitmap words of its literals,
 * which are all the two baselines differ in. The fold's trail is row 0 of `trail` and its
 * length tail[0], left there by the fold, so the host does not wait for it. A work group of
 * GPAP_WAVE_W lanes per row, every lane at gpap_wave_clean's barrier.
 * It copies words and reads no split, so it takes no SHIFT, and needs no atomic.
 * Extent: (rows). Scalars: M, NW. */
__kernel GPAP_WAVE_GROUP
void GPAP_KEY0(rebase)(__global const long *prm, GPAP_ROW_PARAMS(st), GPAP_ROW_PARAMS(ab),
                 GPAP_ROW_PARAMS(trail), __global const int *tail, __global const int *occ_off,
                 __global const int *occ_mid, __global const int *occ_cls,
                 __global const gpap_word *init, __global const uint *ab_init)
{
    __local int seg_s[GPAP_WAVE_W];
    GPAP_STATE_ROWS
    const long k = (long)get_global_id(0) / GPAP_WAVE_W;
    if (k >= prm[GPAP_PRM_N0]) return;              /* a whole group, or none of it */
    const long M = prm[GPAP_PRM_ARG + 0];
    const long NW = prm[GPAP_PRM_ARG + 1];
    const int n = tail[0];
    __global const int *fold = (__global const int *)gpap_row(&trail, 0, 0);   /* piece 0 */
    gpap_wave_clean(gpap_word_row(&st, k, M), init, fold, occ_off, occ_mid, occ_cls, seg_s, n, M);
    gpap_clean_bitmap(gpap_row(&ab, k, NW), ab_init, fold, n, NW, (int)get_local_id(0),
                      GPAP_WAVE_W);
}

/* ------------------------------------------------------------------ vivification */

/* bcp.py::_bcp_vivify_kernel, _bcp_vivify_win_kernel and _bcp_vivify_prefix_kernel: N_JOBS
 * clauses over the rows, one launch, a clause a job, each implied by the formula. Their
 * docstrings are the contract: why each rule is sound, why a window's restores from its base
 * are complete, and why a clause's flags depend on its literal order and the baseline alone,
 * whichever row runs it. The rules run as there:
 *   * THE WALK tests a clause's literals in order, on the clause as it stands: the literal
 *     TRUE and every other literal still in the clause FALSE, from the baseline. A conflict
 *     removes it; a clause stops at one literal.
 *   * THE WINDOWED WALK runs the walk's tests in windows of WIN positions. A window's BASE row
 *     propagates every kept literal outside the window false; the WORK row is brought to the
 *     base, runs each test of the window and goes back to the base after it. A base that
 *     conflicts removes the window's literals in order, as the walk would. A clause of one
 *     window has no base step: its base is the baseline. Program k runs rows 2k (work) and
 *     2k + 1 (base), each found through its own piece: pieces hold whole rows, not pairs.
 *   * THE PREFIX RULE sets a clause's literals false one at a time, each on top of the ones
 *     before, reading each one's value before it sets it: already false, it goes; already true,
 *     the clause ends with it; a conflict ends the clause at the literal that caused it.
 * keep (N_JOBS, B) int8 out: 1 = the literal stays, 0 = it goes or is padding, which sits at
 * the end of a job's row. Only the row that runs a job writes its flags. In a WAVE row lane 0
 * writes them and seeds every propagation, as Triton's thread 0 stores and seeds, and the lanes
 * branch only on what they all read alike. Every row is at the baseline when the launch ends.
 * use (M,) int32 out: STAMP at the clauses used (gpap_use); not read, and it may be no buffer,
 * under STAMP 0. rowsum (rows, 3): entries walked, literals set, and those of them assumed.
 * Extent: (rows), or (rows / 2) for the windowed walk. Scalars: M, NW, B, TRAIL_CAP, N_JOBS,
 * WIN for the windowed walk, STAMP, SHIFT. */

/* A WAVE vivify row's words in `sh`, beside the queue's: the job's clause length, what lane 0
 * left of the clause after a window's base conflicted, and whether lane 0 set a literal for the
 * lanes to propagate (the prefix rule). */
#define GPAP_SH_LEN 3
#define GPAP_SH_ALIVE 4
#define GPAP_SH_RUN 5

/* How each vivify kernel opens a job: the keep flags 1 at every literal and 0 at the padding.
 * Returns the clause's own length. */
int gpap_keep_init(__global const int *row_dec, __global char *row_keep, const int B)
{
    int nl = 0;
    for (int j = 0; j < B; ++j) {
        const int ok = row_dec[j] >= 0;
        row_keep[j] = (char)ok;
        nl += ok;
    }
    return nl;
}

/* bcp.py::_seed_set: seed the job's kept literals onto a row's trail, from t->tail on. With
 * p >= 0, inside [lo, hi) the literal at p TRUE and the others FALSE (a test; the walk tests
 * on the window [0, nl)); with p < 0, every kept literal OUTSIDE [lo, hi) FALSE (a window's
 * base). As gpap_seed: a literal whose negation is true conflicts, one already true is
 * skipped. */
void gpap_seed_set(__global uint *ab_row, __global int *trail_row, __global const int *row_dec,
                   __global const char *row_keep, const int lo, const int hi, const int p,
                   const int nl, gpap_trail *t)
{
    for (int j = 0; j < nl && t->conflict == 0; ++j) {
        const int lj = row_dec[j];
        const int inside = j >= lo && j < hi;
        if (lj < 0 || row_keep[j] == 0 || inside != (p >= 0)) continue;
        const int s = lj ^ (j != p);                /* p's literal true, the others false */
        const uint w = ab_row[s >> 5];              /* s and s^1 share this word */
        if ((w & (1u << ((s ^ 1) & 31))) != 0u) {
            t->conflict = 1;
        } else if ((w & (1u << (s & 31))) == 0u) {
            ab_row[s >> 5] = w | (1u << (s & 31));
            trail_row[t->tail] = s;
            t->tail += 1;
        }
    }
}

/* bcp.py::_kept_in: how many literals of positions [lo, hi) are still in the clause. */
int gpap_kept_in(__global const int *row_dec, __global const char *row_keep, const int lo,
                 const int hi)
{
    int n = 0;
    for (int j = lo; j < hi; ++j) n += row_dec[j] >= 0 && row_keep[j] != 0;
    return n;
}

/* A window's base conflicted, so every test of the window would: its kept literals go, in
 * order, while the clause keeps two. Returns the literals left. */
int gpap_drop_window(__global const int *row_dec, __global char *row_keep, const int lo,
                     const int hi, int alive)
{
    for (int j = lo; j < hi; ++j)
        if (row_dec[j] >= 0 && row_keep[j] != 0 && alive >= 2) {
            row_keep[j] = 0;
            alive -= 1;
        }
    return alive;
}

/* The walk, WAVE = 0: one work item per row. */
void gpap_vivify_scalar_row(__global const long *prm, const gpap_rows *st, const gpap_rows *ab,
                            __global const int *dec, __global const int *occ_off,
                            __global const int *occ_mid, __global const int *occ_cls,
                            __global const gpap_word *init, __global const uint *ab_init,
                            const gpap_rows *trail, volatile __global int *next,
                            __global char *keep, __global long *rowsum, __global int *use,
                            const int SHIFT, const int STOP)
{
    const long k = (long)get_global_id(0);
    if (k >= prm[GPAP_PRM_N0]) return;
    const long M = prm[GPAP_PRM_ARG + 0];
    const long NW = prm[GPAP_PRM_ARG + 1];
    const int B = (int)prm[GPAP_PRM_ARG + 2];
    const int TRAIL_CAP = (int)prm[GPAP_PRM_ARG + 3];
    const int n_jobs = (int)prm[GPAP_PRM_ARG + 4];
    const int STAMP = (int)prm[GPAP_PRM_ARG + 5];
    __global gpap_word *st_row = gpap_word_row(st, k, M);
    __global uint *ab_row = gpap_row(ab, k, NW);
    __global int *trail_row = (__global int *)gpap_row(trail, k, TRAIL_CAP);

    const int start = STOP ? next[1] : 0;
    const long deadline = STOP ? ((volatile __global long *)next)[1] : 0;

    long sum_ops = 0, sum_props = 0, sum_decs = 0;
    for (;;) {
        const int job = gpap_claim(next, start, deadline);
        if (job >= n_jobs) break;
        __global const int *row_dec = dec + (long)job * B;
        __global char *row_keep = keep + (long)job * B;
        const int nl = gpap_keep_init(row_dec, row_keep, B);
        int alive = nl;
        for (int p = 0; p < nl; ++p) {
            if (row_dec[p] < 0 || row_keep[p] == 0 || alive < 2) continue;
            gpap_trail t = {0, 0, 0, 0};
            gpap_seed_set(ab_row, trail_row, row_dec, row_keep, 0, nl, p, nl, &t);
            sum_decs += t.tail;
            gpap_propagate(st_row, ab_row, trail_row, occ_off, occ_mid, occ_cls, &t, TRAIL_CAP,
                           SHIFT, use, STAMP);
            sum_ops += t.nops;
            sum_props += t.tail;
            if (t.conflict != 0) {
                row_keep[p] = 0;
                alive -= 1;
            }
            gpap_restore_row(st_row, ab_row, init, ab_init, trail_row, occ_off, occ_mid, occ_cls,
                             t.tail, M, NW);
        }
    }
    rowsum[k * 3] = sum_ops;
    rowsum[k * 3 + 1] = sum_props;
    rowsum[k * 3 + 2] = sum_decs;
}

/* The walk, WAVE = 1: a work group of GPAP_WAVE_W lanes per row. Lane 0 takes the job, sets
 * its flags and hands the lanes its length. Every lane then reads a position's flag, which only
 * that position's own test rewrites, and counts the literals left from the conflicts the
 * propagation gives them all, so they take every branch together. Lane 0 seeds a test, the
 * lanes propagate it and restore the row. A barrier closes each job, so lane 0 writes the next
 * one's words only once every lane has read this one's. */
void gpap_vivify_wave_row(__global const long *prm, const gpap_rows *st, const gpap_rows *ab,
                          __global const int *dec, __global const int *occ_off,
                          __global const int *occ_mid, __global const int *occ_cls,
                          __global const gpap_word *init, __global const uint *ab_init,
                          const gpap_rows *trail, volatile __global int *next,
                          __global char *keep, __global long *rowsum, __global int *use,
                          volatile __local int *sh, __local int *seg_s, __local int *seg_e,
                          __local uint *seg_neg,
                          const int SHIFT, const int STOP)
{
    const int W = GPAP_WAVE_W;
    const int lane = (int)get_local_id(0);
    const long k = (long)get_global_id(0) / W;
    if (k >= prm[GPAP_PRM_N0]) return;              /* a whole group, or none of it */
    const long M = prm[GPAP_PRM_ARG + 0];
    const long NW = prm[GPAP_PRM_ARG + 1];
    const int B = (int)prm[GPAP_PRM_ARG + 2];
    const int TRAIL_CAP = (int)prm[GPAP_PRM_ARG + 3];
    const int n_jobs = (int)prm[GPAP_PRM_ARG + 4];
    const int STAMP = (int)prm[GPAP_PRM_ARG + 5];
    __global gpap_word *st_row = gpap_word_row(st, k, M);
    __global uint *ab_row = gpap_row(ab, k, NW);
    __global int *trail_row = (__global int *)gpap_row(trail, k, TRAIL_CAP);

    const int start = STOP ? next[1] : 0;
    const long deadline = STOP ? ((volatile __global long *)next)[1] : 0;

    long sum_ops = 0, sum_props = 0, sum_decs = 0;  /* lane 0's */
    for (;;) {
        if (lane == 0) {
            const int taken = gpap_claim(next, start, deadline);
            sh[GPAP_SH_JOB] = taken < n_jobs ? taken : -1;
            if (taken < n_jobs)
                sh[GPAP_SH_LEN] = gpap_keep_init(dec + (long)taken * B, keep + (long)taken * B, B);
        }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);   /* the flags before any lane */
        const int job = sh[GPAP_SH_JOB];
        if (job < 0) break;
        const int nl = sh[GPAP_SH_LEN];
        __global const int *row_dec = dec + (long)job * B;
        __global char *row_keep = keep + (long)job * B;
        int alive = nl;                             /* alike in every lane */
        for (int p = 0; p < nl; ++p) {
            if (row_dec[p] < 0 || row_keep[p] == 0 || alive < 2) continue;
            if (lane == 0) {
                gpap_trail t = {0, 0, 0, 0};
                gpap_seed_set(ab_row, trail_row, row_dec, row_keep, 0, nl, p, nl, &t);
                sum_decs += t.tail;
                sh[GPAP_SH_TAIL] = t.tail;
                sh[GPAP_SH_CONFLICT] = t.conflict;
            }
            barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
            int tail = 0, conflicted = 0, n_ops = 0;
            gpap_wave_propagate(st_row, ab_row, trail_row, occ_off, occ_cls, sh, seg_s, seg_e,
                                seg_neg, 0, TRAIL_CAP, SHIFT, &tail, &conflicted, &n_ops, use,
                                STAMP);
            if (lane == 0) {
                sum_ops += n_ops;
                sum_props += tail;
                if (conflicted != 0) row_keep[p] = 0;
            }
            if (conflicted != 0) alive -= 1;
            gpap_wave_restore(st_row, ab_row, init, ab_init, trail_row, occ_off, occ_mid, occ_cls,
                              seg_s, tail, M, NW);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0) {
        rowsum[k * 3] = sum_ops;
        rowsum[k * 3 + 1] = sum_props;
        rowsum[k * 3 + 2] = sum_decs;
    }
}

/* The windowed walk, WAVE = 0: one work item per program, which runs two rows. A window is a
 * run of steps: step lo - 1 is its base, on the base row, and steps lo..hi-1 its tests, on the
 * work row. */
void gpap_vivify_win_scalar_row(__global const long *prm, const gpap_rows *st,
                                const gpap_rows *ab, __global const int *dec,
                                __global const int *occ_off, __global const int *occ_mid,
                                __global const int *occ_cls, __global const gpap_word *init,
                                __global const uint *ab_init, const gpap_rows *trail,
                                volatile __global int *next, __global char *keep,
                                __global long *rowsum, __global int *use, const int SHIFT,
                                const int STOP)
{
    const long k = (long)get_global_id(0);
    if (k >= prm[GPAP_PRM_N0]) return;
    const long M = prm[GPAP_PRM_ARG + 0];
    const long NW = prm[GPAP_PRM_ARG + 1];
    const int B = (int)prm[GPAP_PRM_ARG + 2];
    const int TRAIL_CAP = (int)prm[GPAP_PRM_ARG + 3];
    const int n_jobs = (int)prm[GPAP_PRM_ARG + 4];
    const int WIN = (int)prm[GPAP_PRM_ARG + 5];
    const int STAMP = (int)prm[GPAP_PRM_ARG + 6];
    __global gpap_word *st_w = gpap_word_row(st, 2 * k, M);   /* the work row */
    __global gpap_word *st_b = gpap_word_row(st, 2 * k + 1, M);   /* the base row */
    __global uint *ab_w = gpap_row(ab, 2 * k, NW);
    __global uint *ab_b = gpap_row(ab, 2 * k + 1, NW);
    __global int *tr_w = (__global int *)gpap_row(trail, 2 * k, TRAIL_CAP);
    __global int *tr_b = (__global int *)gpap_row(trail, 2 * k + 1, TRAIL_CAP);

    const int start = STOP ? next[1] : 0;
    const long deadline = STOP ? ((volatile __global long *)next)[1] : 0;

    long sum_ops = 0, sum_props = 0, sum_decs = 0;
    for (;;) {
        const int job = gpap_claim(next, start, deadline);
        if (job >= n_jobs) break;
        __global const int *row_dec = dec + (long)job * B;
        __global char *row_keep = keep + (long)job * B;
        const int nl = gpap_keep_init(row_dec, row_keep, B);
        int alive = nl;
        const int own = nl > WIN;                   /* 0: a clause of one window, whose base is
                                                     * the baseline (bcp.py) */
        __global const gpap_word *src = own ? (__global const gpap_word *)st_b : init;
        __global const uint *ab_src = own ? (__global const uint *)ab_b : ab_init;
        for (int lo = 0; lo < nl && alive >= 2;) {
            const int hi = WIN < nl - lo ? lo + WIN : nl;   /* no overflow at a large WIN */
            if (gpap_kept_in(row_dec, row_keep, lo, hi) > 0) {
                int tb = 0;                         /* the base's trail length */
                int live = 1;                       /* 0 once the base conflicts: no test then */
                for (int p = lo - own; p < hi && live != 0; ++p) {
                    const int base = p < lo;
                    if (!base && (row_dec[p] < 0 || row_keep[p] == 0 || alive < 2)) continue;
                    __global gpap_word *st_r = base ? st_b : st_w;
                    __global uint *ab_r = base ? ab_b : ab_w;
                    __global int *tr_r = base ? tr_b : tr_w;
                    gpap_trail t = {0, 0, 0, 0};
                    gpap_seed_set(ab_r, tr_r, row_dec, row_keep, lo, hi, base ? -1 : p, nl, &t);
                    sum_decs += t.tail;
                    gpap_propagate(st_r, ab_r, tr_r, occ_off, occ_mid, occ_cls, &t, TRAIL_CAP,
                                   SHIFT, use, STAMP);
                    sum_ops += t.nops;
                    sum_props += t.tail;
                    if (base) {
                        tb = t.tail;
                        if (t.conflict != 0) {
                            alive = gpap_drop_window(row_dec, row_keep, lo, hi, alive);
                            gpap_restore_row(st_b, ab_b, init, ab_init, tr_b, occ_off, occ_mid,
                                             occ_cls, tb, M, NW);
                            live = 0;
                        } else {            /* the work row to the base: what its trail touched */
                            gpap_restore_row(st_w, ab_w, st_b, ab_b, tr_b, occ_off, occ_mid,
                                             occ_cls, tb, M, NW);
                        }
                    } else {
                        if (t.conflict != 0) {
                            row_keep[p] = 0;
                            alive -= 1;
                        }
                        gpap_restore_row(st_w, ab_w, src, ab_src, tr_w, occ_off, occ_mid, occ_cls,
                                         t.tail, M, NW);   /* back to the base */
                    }
                }
                if (live != 0 && own != 0) {        /* both rows back, over the base's trail */
                    gpap_restore_row(st_w, ab_w, init, ab_init, tr_b, occ_off, occ_mid, occ_cls,
                                     tb, M, NW);
                    gpap_restore_row(st_b, ab_b, init, ab_init, tr_b, occ_off, occ_mid, occ_cls,
                                     tb, M, NW);
                }
            }
            lo = hi;
        }
    }
    rowsum[k * 3] = sum_ops;
    rowsum[k * 3 + 1] = sum_props;
    rowsum[k * 3 + 2] = sum_decs;
}

/* The windowed walk, WAVE = 1: a work group of GPAP_WAVE_W lanes per program, which runs two
 * rows. The lanes branch as in the walk's WAVE row, on flags only lane 0 writes, read where no
 * write since the job's barrier touched them, and on the literals left, which every lane counts
 * alike but after a base conflict: lane 0 then hands the lanes what it left (GPAP_SH_ALIVE),
 * read after the restore's barriers. */
void gpap_vivify_win_wave_row(__global const long *prm, const gpap_rows *st, const gpap_rows *ab,
                              __global const int *dec, __global const int *occ_off,
                              __global const int *occ_mid, __global const int *occ_cls,
                              __global const gpap_word *init, __global const uint *ab_init,
                              const gpap_rows *trail, volatile __global int *next,
                              __global char *keep, __global long *rowsum, __global int *use,
                              volatile __local int *sh, __local int *seg_s, __local int *seg_e,
                              __local uint *seg_neg, const int SHIFT, const int STOP)
{
    const int W = GPAP_WAVE_W;
    const int lane = (int)get_local_id(0);
    const long k = (long)get_global_id(0) / W;
    if (k >= prm[GPAP_PRM_N0]) return;              /* a whole group, or none of it */
    const long M = prm[GPAP_PRM_ARG + 0];
    const long NW = prm[GPAP_PRM_ARG + 1];
    const int B = (int)prm[GPAP_PRM_ARG + 2];
    const int TRAIL_CAP = (int)prm[GPAP_PRM_ARG + 3];
    const int n_jobs = (int)prm[GPAP_PRM_ARG + 4];
    const int WIN = (int)prm[GPAP_PRM_ARG + 5];
    const int STAMP = (int)prm[GPAP_PRM_ARG + 6];
    __global gpap_word *st_w = gpap_word_row(st, 2 * k, M);   /* the work row */
    __global gpap_word *st_b = gpap_word_row(st, 2 * k + 1, M);   /* the base row */
    __global uint *ab_w = gpap_row(ab, 2 * k, NW);
    __global uint *ab_b = gpap_row(ab, 2 * k + 1, NW);
    __global int *tr_w = (__global int *)gpap_row(trail, 2 * k, TRAIL_CAP);
    __global int *tr_b = (__global int *)gpap_row(trail, 2 * k + 1, TRAIL_CAP);

    const int start = STOP ? next[1] : 0;
    const long deadline = STOP ? ((volatile __global long *)next)[1] : 0;

    long sum_ops = 0, sum_props = 0, sum_decs = 0;  /* lane 0's */
    for (;;) {
        if (lane == 0) {
            const int taken = gpap_claim(next, start, deadline);
            sh[GPAP_SH_JOB] = taken < n_jobs ? taken : -1;
            if (taken < n_jobs)
                sh[GPAP_SH_LEN] = gpap_keep_init(dec + (long)taken * B, keep + (long)taken * B, B);
        }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);   /* the flags before any lane */
        const int job = sh[GPAP_SH_JOB];
        if (job < 0) break;
        const int nl = sh[GPAP_SH_LEN];
        __global const int *row_dec = dec + (long)job * B;
        __global char *row_keep = keep + (long)job * B;
        int alive = nl;                             /* alike in every lane */
        const int own = nl > WIN;                   /* 0: a clause of one window, whose base is
                                                     * the baseline (bcp.py) */
        __global const gpap_word *src = own ? (__global const gpap_word *)st_b : init;
        __global const uint *ab_src = own ? (__global const uint *)ab_b : ab_init;
        for (int lo = 0; lo < nl && alive >= 2;) {
            const int hi = WIN < nl - lo ? lo + WIN : nl;
            if (gpap_kept_in(row_dec, row_keep, lo, hi) > 0) {
                int tb = 0, live = 1;               /* alike in every lane */
                for (int p = lo - own; p < hi && live != 0; ++p) {
                    const int base = p < lo;
                    if (!base && (row_dec[p] < 0 || row_keep[p] == 0 || alive < 2)) continue;
                    __global gpap_word *st_r = base ? st_b : st_w;
                    __global uint *ab_r = base ? ab_b : ab_w;
                    __global int *tr_r = base ? tr_b : tr_w;
                    if (lane == 0) {
                        gpap_trail t = {0, 0, 0, 0};
                        gpap_seed_set(ab_r, tr_r, row_dec, row_keep, lo, hi, base ? -1 : p, nl,
                                      &t);
                        sum_decs += t.tail;
                        sh[GPAP_SH_TAIL] = t.tail;
                        sh[GPAP_SH_CONFLICT] = t.conflict;
                    }
                    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
                    int tail = 0, conflicted = 0, n_ops = 0;
                    gpap_wave_propagate(st_r, ab_r, tr_r, occ_off, occ_cls, sh, seg_s, seg_e,
                                        seg_neg, 0, TRAIL_CAP, SHIFT, &tail, &conflicted, &n_ops,
                                        use, STAMP);
                    if (lane == 0) {
                        sum_ops += n_ops;
                        sum_props += tail;
                    }
                    if (base) {
                        tb = tail;
                        if (conflicted != 0) {
                            if (lane == 0)
                                sh[GPAP_SH_ALIVE] = gpap_drop_window(row_dec, row_keep, lo, hi,
                                                                     alive);
                            gpap_wave_restore(st_b, ab_b, init, ab_init, tr_b, occ_off, occ_mid,
                                              occ_cls, seg_s, tb, M, NW);
                            alive = sh[GPAP_SH_ALIVE];
                            live = 0;
                        } else {            /* the work row to the base: what its trail touched */
                            gpap_wave_restore(st_w, ab_w, st_b, ab_b, tr_b, occ_off, occ_mid,
                                              occ_cls, seg_s, tb, M, NW);
                        }
                    } else {
                        if (lane == 0 && conflicted != 0) row_keep[p] = 0;
                        if (conflicted != 0) alive -= 1;
                        gpap_wave_restore(st_w, ab_w, src, ab_src, tr_w, occ_off, occ_mid, occ_cls,
                                          seg_s, tail, M, NW);   /* back to the base */
                    }
                }
                if (live != 0 && own != 0) {        /* both rows back, over the base's trail */
                    gpap_wave_restore(st_w, ab_w, init, ab_init, tr_b, occ_off, occ_mid, occ_cls,
                                      seg_s, tb, M, NW);
                    gpap_wave_restore(st_b, ab_b, init, ab_init, tr_b, occ_off, occ_mid, occ_cls,
                                      seg_s, tb, M, NW);
                }
            }
            lo = hi;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0) {
        rowsum[k * 3] = sum_ops;
        rowsum[k * 3 + 1] = sum_props;
        rowsum[k * 3 + 2] = sum_decs;
    }
}

/* The prefix rule, WAVE = 0: one work item per row. The row restores itself once, after the
 * clause. A clause keeps at least one literal: when every literal is false at the baseline,
 * the first stays. */
void gpap_vivify_prefix_scalar_row(__global const long *prm, const gpap_rows *st,
                                   const gpap_rows *ab, __global const int *dec,
                                   __global const int *occ_off, __global const int *occ_mid,
                                   __global const int *occ_cls, __global const gpap_word *init,
                                   __global const uint *ab_init, const gpap_rows *trail,
                                   volatile __global int *next, __global char *keep,
                                   __global long *rowsum, __global int *use, const int SHIFT,
                                   const int STOP)
{
    const long k = (long)get_global_id(0);
    if (k >= prm[GPAP_PRM_N0]) return;
    const long M = prm[GPAP_PRM_ARG + 0];
    const long NW = prm[GPAP_PRM_ARG + 1];
    const int B = (int)prm[GPAP_PRM_ARG + 2];
    const int TRAIL_CAP = (int)prm[GPAP_PRM_ARG + 3];
    const int n_jobs = (int)prm[GPAP_PRM_ARG + 4];
    const int STAMP = (int)prm[GPAP_PRM_ARG + 5];
    __global gpap_word *st_row = gpap_word_row(st, k, M);
    __global uint *ab_row = gpap_row(ab, k, NW);
    __global int *trail_row = (__global int *)gpap_row(trail, k, TRAIL_CAP);

    const int start = STOP ? next[1] : 0;
    const long deadline = STOP ? ((volatile __global long *)next)[1] : 0;

    long sum_ops = 0, sum_props = 0, sum_decs = 0;
    for (;;) {
        const int job = gpap_claim(next, start, deadline);
        if (job >= n_jobs) break;
        __global const int *row_dec = dec + (long)job * B;
        __global char *row_keep = keep + (long)job * B;
        gpap_trail t = {0, 0, 0, 0};                /* the clause's literals set false so far */
        int done = 0, nkept = 0;
        for (int p = 0; p < B; ++p) {
            const int litp = row_dec[p];
            int kp = 0;
            if (litp >= 0 && done == 0) {
                const uint w = ab_row[litp >> 5];   /* litp and litp^1 share this word */
                if ((w & (1u << (litp & 31))) != 0u) {
                    kp = 1;                         /* forced true: the clause ends here */
                    done = 1;
                } else if ((w & (1u << ((litp ^ 1) & 31))) == 0u) {
                    const int s = litp ^ 1;         /* free: kept, set false, propagated */
                    ab_row[s >> 5] = w | (1u << (s & 31));
                    trail_row[t.tail] = s;
                    t.tail += 1;
                    t.conflict = 0;
                    t.nops = 0;
                    gpap_propagate(st_row, ab_row, trail_row, occ_off, occ_mid, occ_cls, &t,
                                   TRAIL_CAP, SHIFT, use, STAMP);
                    sum_ops += t.nops;
                    sum_decs += 1;
                    kp = 1;
                    if (t.conflict != 0) done = 1;  /* the clause ends at this literal */
                }                                   /* else forced false: it goes */
            }
            row_keep[p] = (char)kp;
            nkept += kp;
        }
        if (nkept == 0 && row_dec[0] >= 0) row_keep[0] = 1;   /* every literal false at the root */
        sum_props += t.tail;
        gpap_restore_row(st_row, ab_row, init, ab_init, trail_row, occ_off, occ_mid, occ_cls,
                         t.tail, M, NW);
    }
    rowsum[k * 3] = sum_ops;
    rowsum[k * 3 + 1] = sum_props;
    rowsum[k * 3 + 2] = sum_decs;
}

/* The prefix rule, WAVE = 1: a work group of GPAP_WAVE_W lanes per row. Lane 0 reads the
 * clause's literals in order up to the next free one, writing the flags of those it passes,
 * sets that one false and tells the lanes (GPAP_SH_RUN), which propagate it on top of what
 * the clause set before: the scalar row's steps, with the lanes meeting only where a literal
 * propagates. A barrier after each propagation lets every lane finish reading `sh`, and lands
 * the lanes' atomics, before lane 0 reads the next literal's value and writes `sh` again. */
void gpap_vivify_prefix_wave_row(__global const long *prm, const gpap_rows *st,
                                 const gpap_rows *ab, __global const int *dec,
                                 __global const int *occ_off, __global const int *occ_mid,
                                 __global const int *occ_cls, __global const gpap_word *init,
                                 __global const uint *ab_init, const gpap_rows *trail,
                                 volatile __global int *next, __global char *keep,
                                 __global long *rowsum, __global int *use,
                                 volatile __local int *sh,
                                 __local int *seg_s, __local int *seg_e, __local uint *seg_neg,
                                 const int SHIFT, const int STOP)
{
    const int W = GPAP_WAVE_W;
    const int lane = (int)get_local_id(0);
    const long k = (long)get_global_id(0) / W;
    if (k >= prm[GPAP_PRM_N0]) return;              /* a whole group, or none of it */
    const long M = prm[GPAP_PRM_ARG + 0];
    const long NW = prm[GPAP_PRM_ARG + 1];
    const int B = (int)prm[GPAP_PRM_ARG + 2];
    const int TRAIL_CAP = (int)prm[GPAP_PRM_ARG + 3];
    const int n_jobs = (int)prm[GPAP_PRM_ARG + 4];
    const int STAMP = (int)prm[GPAP_PRM_ARG + 5];
    __global gpap_word *st_row = gpap_word_row(st, k, M);
    __global uint *ab_row = gpap_row(ab, k, NW);
    __global int *trail_row = (__global int *)gpap_row(trail, k, TRAIL_CAP);

    const int start = STOP ? next[1] : 0;
    const long deadline = STOP ? ((volatile __global long *)next)[1] : 0;

    long sum_ops = 0, sum_props = 0, sum_decs = 0;  /* lane 0's */
    for (;;) {
        if (lane == 0) {
            const int taken = gpap_claim(next, start, deadline);
            sh[GPAP_SH_JOB] = taken < n_jobs ? taken : -1;
        }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
        const int job = sh[GPAP_SH_JOB];
        if (job < 0) break;
        __global const int *row_dec = dec + (long)job * B;
        __global char *row_keep = keep + (long)job * B;
        int head = 0, tail = 0;                     /* alike in every lane */
        int p = 0, done = 0, nkept = 0;             /* lane 0's */
        for (;;) {
            if (lane == 0) {
                int run = 0;
                for (; p < B && run == 0; ++p) {
                    const int litp = row_dec[p];
                    int kp = 0;
                    if (litp >= 0 && done == 0) {
                        const uint w = ab_row[litp >> 5];
                        if ((w & (1u << (litp & 31))) != 0u) {
                            kp = 1;                 /* forced true: the clause ends here */
                            done = 1;
                        } else if ((w & (1u << ((litp ^ 1) & 31))) == 0u) {
                            const int s = litp ^ 1; /* free: kept, set false, propagated */
                            ab_row[s >> 5] = w | (1u << (s & 31));
                            trail_row[tail] = s;
                            tail += 1;
                            kp = 1;
                            run = 1;
                        }                           /* else forced false: it goes */
                    }
                    row_keep[p] = (char)kp;
                    nkept += kp;
                }
                sh[GPAP_SH_RUN] = run;
                sh[GPAP_SH_TAIL] = tail;
                sh[GPAP_SH_CONFLICT] = 0;
            }
            barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
            if (sh[GPAP_SH_RUN] == 0) break;
            int conflicted = 0, n_ops = 0;
            gpap_wave_propagate(st_row, ab_row, trail_row, occ_off, occ_cls, sh, seg_s, seg_e,
                                seg_neg, head, TRAIL_CAP, SHIFT, &tail, &conflicted, &n_ops, use,
                                STAMP);
            head = tail;
            if (lane == 0) {
                sum_ops += n_ops;
                sum_decs += 1;
                if (conflicted != 0) done = 1;      /* the clause ends at this literal */
            }
            barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
        }
        if (lane == 0) {
            if (nkept == 0 && row_dec[0] >= 0) row_keep[0] = 1;   /* every literal false */
            sum_props += tail;
        }
        gpap_wave_restore(st_row, ab_row, init, ab_init, trail_row, occ_off, occ_mid, occ_cls,
                          seg_s, tail, M, NW);
    }
    if (lane == 0) {
        rowsum[k * 3] = sum_ops;
        rowsum[k * 3 + 1] = sum_props;
        rowsum[k * 3 + 2] = sum_decs;
    }
}

#define GPAP_VIVIFY_KERNEL(NAME, SHIFT, STOP)                                                 \
    __kernel void NAME(__global const long *prm, GPAP_ROW_PARAMS(st), GPAP_ROW_PARAMS(ab),   \
                       __global const int *dec, __global const int *occ_off,                 \
                       __global const int *occ_mid, __global const int *occ_cls,             \
                       __global const gpap_word *init, __global const uint *ab_init,              \
                       GPAP_ROW_PARAMS(trail), __global int *next, __global char *keep,      \
                       __global long *rowsum, __global int *use)                             \
    {                                                                                         \
        GPAP_STATE_ROWS                                                                       \
        gpap_vivify_scalar_row(prm, &st, &ab, dec, occ_off, occ_mid, occ_cls, init, ab_init, \
                               &trail, (volatile __global int *)next, keep, rowsum, use,     \
                               SHIFT, STOP);                                                 \
    }

#define GPAP_VIVIFY_WAVE_KERNEL(NAME, SHIFT, STOP)                                            \
    __kernel GPAP_WAVE_GROUP                                                                  \
    void NAME(__global const long *prm, GPAP_ROW_PARAMS(st), GPAP_ROW_PARAMS(ab),            \
                       __global const int *dec, __global const int *occ_off,                 \
                       __global const int *occ_mid, __global const int *occ_cls,             \
                       __global const gpap_word *init, __global const uint *ab_init,              \
                       GPAP_ROW_PARAMS(trail), __global int *next, __global char *keep,      \
                       __global long *rowsum, __global int *use)                             \
    {                                                                                         \
        volatile __local int sh[GPAP_SH_LEN + 1];                                             \
        __local int seg_s[GPAP_WAVE_W];                                                       \
        __local int seg_e[GPAP_WAVE_W];                                                       \
        __local uint seg_neg[GPAP_WAVE_W];                                                    \
        GPAP_STATE_ROWS                                                                       \
        gpap_vivify_wave_row(prm, &st, &ab, dec, occ_off, occ_mid, occ_cls, init, ab_init,   \
                             &trail, (volatile __global int *)next, keep, rowsum, use, sh,   \
                             seg_s, seg_e, seg_neg, SHIFT, STOP);                            \
    }

#define GPAP_VIVIFY_WIN_KERNEL(NAME, SHIFT, STOP)                                             \
    __kernel void NAME(__global const long *prm, GPAP_ROW_PARAMS(st), GPAP_ROW_PARAMS(ab),   \
                       __global const int *dec, __global const int *occ_off,                 \
                       __global const int *occ_mid, __global const int *occ_cls,             \
                       __global const gpap_word *init, __global const uint *ab_init,              \
                       GPAP_ROW_PARAMS(trail), __global int *next, __global char *keep,      \
                       __global long *rowsum, __global int *use)                             \
    {                                                                                         \
        GPAP_STATE_ROWS                                                                       \
        gpap_vivify_win_scalar_row(prm, &st, &ab, dec, occ_off, occ_mid, occ_cls, init,      \
                                   ab_init, &trail, (volatile __global int *)next, keep,     \
                                   rowsum, use, SHIFT, STOP);                                \
    }

#define GPAP_VIVIFY_WIN_WAVE_KERNEL(NAME, SHIFT, STOP)                                        \
    __kernel GPAP_WAVE_GROUP                                                                  \
    void NAME(__global const long *prm, GPAP_ROW_PARAMS(st), GPAP_ROW_PARAMS(ab),            \
                       __global const int *dec, __global const int *occ_off,                 \
                       __global const int *occ_mid, __global const int *occ_cls,             \
                       __global const gpap_word *init, __global const uint *ab_init,              \
                       GPAP_ROW_PARAMS(trail), __global int *next, __global char *keep,      \
                       __global long *rowsum, __global int *use)                             \
    {                                                                                         \
        volatile __local int sh[GPAP_SH_ALIVE + 1];                                           \
        __local int seg_s[GPAP_WAVE_W];                                                       \
        __local int seg_e[GPAP_WAVE_W];                                                       \
        __local uint seg_neg[GPAP_WAVE_W];                                                    \
        GPAP_STATE_ROWS                                                                       \
        gpap_vivify_win_wave_row(prm, &st, &ab, dec, occ_off, occ_mid, occ_cls, init,        \
                                 ab_init, &trail, (volatile __global int *)next, keep,       \
                                 rowsum, use, sh, seg_s, seg_e, seg_neg, SHIFT, STOP);       \
    }

#define GPAP_VIVIFY_PREFIX_KERNEL(NAME, SHIFT, STOP)                                          \
    __kernel void NAME(__global const long *prm, GPAP_ROW_PARAMS(st), GPAP_ROW_PARAMS(ab),   \
                       __global const int *dec, __global const int *occ_off,                 \
                       __global const int *occ_mid, __global const int *occ_cls,             \
                       __global const gpap_word *init, __global const uint *ab_init,              \
                       GPAP_ROW_PARAMS(trail), __global int *next, __global char *keep,      \
                       __global long *rowsum, __global int *use)                             \
    {                                                                                         \
        GPAP_STATE_ROWS                                                                       \
        gpap_vivify_prefix_scalar_row(prm, &st, &ab, dec, occ_off, occ_mid, occ_cls, init,   \
                                      ab_init, &trail, (volatile __global int *)next, keep,  \
                                      rowsum, use, SHIFT, STOP);                             \
    }

#define GPAP_VIVIFY_PREFIX_WAVE_KERNEL(NAME, SHIFT, STOP)                                     \
    __kernel GPAP_WAVE_GROUP                                                                  \
    void NAME(__global const long *prm, GPAP_ROW_PARAMS(st), GPAP_ROW_PARAMS(ab),            \
                       __global const int *dec, __global const int *occ_off,                 \
                       __global const int *occ_mid, __global const int *occ_cls,             \
                       __global const gpap_word *init, __global const uint *ab_init,              \
                       GPAP_ROW_PARAMS(trail), __global int *next, __global char *keep,      \
                       __global long *rowsum, __global int *use)                             \
    {                                                                                         \
        volatile __local int sh[GPAP_SH_RUN + 1];                                             \
        __local int seg_s[GPAP_WAVE_W];                                                       \
        __local int seg_e[GPAP_WAVE_W];                                                       \
        __local uint seg_neg[GPAP_WAVE_W];                                                    \
        GPAP_STATE_ROWS                                                                       \
        gpap_vivify_prefix_wave_row(prm, &st, &ab, dec, occ_off, occ_mid, occ_cls, init,     \
                                    ab_init, &trail, (volatile __global int *)next, keep,    \
                                    rowsum, use, sh, seg_s, seg_e, seg_neg, SHIFT, STOP);    \
    }

/* Each in the queue kernel's two builds (bcp.py, _claim). */
GPAP_VIVIFY_KERNEL(GPAP_KEY(vivify, _w0), GPAP_SPLIT(prm, 6), 0)
GPAP_VIVIFY_WIN_KERNEL(GPAP_KEY(vivify_win, _w0), GPAP_SPLIT(prm, 7), 0)
GPAP_VIVIFY_PREFIX_KERNEL(GPAP_KEY(vivify_prefix, _w0), GPAP_SPLIT(prm, 6), 0)
#ifdef GPAP_WAVE_WORD
GPAP_VIVIFY_WAVE_KERNEL(GPAP_KEY(vivify, _w1), GPAP_SPLIT(prm, 6), 0)
GPAP_VIVIFY_WIN_WAVE_KERNEL(GPAP_KEY(vivify_win, _w1), GPAP_SPLIT(prm, 7), 0)
GPAP_VIVIFY_PREFIX_WAVE_KERNEL(GPAP_KEY(vivify_prefix, _w1), GPAP_SPLIT(prm, 6), 0)
#endif
#ifdef GPAP_HAS_CLOCK
GPAP_VIVIFY_KERNEL(GPAP_KEY(vivify_stop, _w0), GPAP_SPLIT(prm, 6), 1)
GPAP_VIVIFY_WIN_KERNEL(GPAP_KEY(vivify_win_stop, _w0), GPAP_SPLIT(prm, 7), 1)
GPAP_VIVIFY_PREFIX_KERNEL(GPAP_KEY(vivify_prefix_stop, _w0), GPAP_SPLIT(prm, 6), 1)
#ifdef GPAP_WAVE_WORD
GPAP_VIVIFY_WAVE_KERNEL(GPAP_KEY(vivify_stop, _w1), GPAP_SPLIT(prm, 6), 1)
GPAP_VIVIFY_WIN_WAVE_KERNEL(GPAP_KEY(vivify_win_stop, _w1), GPAP_SPLIT(prm, 7), 1)
GPAP_VIVIFY_PREFIX_WAVE_KERNEL(GPAP_KEY(vivify_prefix_stop, _w1), GPAP_SPLIT(prm, 6), 1)
#endif
#endif

/* ------------------------------------------------------------------ support kernels */

/* The kernels that read no packed word are the int32 program's alone (GPAP_WORD64, above):
 * every one here but sound_rows. A packed row is copied as the uints it is made of. */
#ifndef GPAP_WORD64
/* helpers.py::bcast_rows — dst (K, n_cols) int32 <- src (n_cols,) broadcast over rows. `dst`
 * is a row buffer. Extent: (K, n_cols). Scalars: n_cols. */
__kernel void gpap_bcast_rows(__global const long *prm, GPAP_ROW_PARAMS(dst),
                              __global const int *src)
{
    const gpap_rows dst = GPAP_ROW_SET(dst, 0);
    GPAP_GRID_ITEM(prm, r, c0)
    const long n_cols = prm[GPAP_PRM_N1];
    if (r >= prm[GPAP_PRM_N0]) return;
    const long c1 = c0 + prm[GPAP_PRM_CHUNK] < n_cols ? c0 + prm[GPAP_PRM_CHUNK] : n_cols;
    __global int *row = (__global int *)gpap_row(&dst, r, n_cols);
    for (long c = c0; c < c1; ++c) row[c] = src[c];
}

/* helpers.py::fill_i8 — dst (n,) int8 <- value. Extent: (n). Scalars: value, n. */
__kernel void gpap_fill_i8(__global const long *prm, __global char *dst)
{
    const long i = (long)get_global_id(0);
    if (i >= prm[GPAP_PRM_N0]) return;
    dst[i] = (char)prm[GPAP_PRM_ARG + 0];
}

/* helpers.py::complete_mask — per row: out = active AND no free variable among the pair mask.
 * A pair (2v, 2v+1) is free iff both bits are 0: the even bit of ~(w | w >> 1), which `pm`
 * selects. Extent: (K). Scalars: NW. */
__kernel void gpap_complete_mask(__global const long *prm, GPAP_ROW_PARAMS(ab),
                                 __global const uint *pm, __global const char *act,
                                 __global char *out)
{
    const gpap_rows ab = GPAP_ROW_SET(ab, 0);
    const long k = (long)get_global_id(0);
    if (k >= prm[GPAP_PRM_N0]) return;
    const long NW = prm[GPAP_PRM_ARG + 0];
    __global const uint *ab_row = gpap_row(&ab, k, NW);
    int sel = act[k] != 0;
    for (long i = 0; sel && i < NW; ++i) {
        const uint w = ab_row[i];
        if (((~(w | (w >> 1))) & pm[i]) != 0u) sel = 0;
    }
    out[k] = (char)sel;
}

#endif /* GPAP_WORD64 */

/* helpers.py::sound_rows — per selected row i: bad[i] = 1 iff some clause is EMPTIED. Long
 * clauses read their packed word's count, binary and unit clauses the bitmap through the
 * (n_pairs, 2) pair list. Extent: (n_rows). Scalars: M, NW, n_pairs, SHIFT. */
#define GPAP_SOUND_ROWS_KERNEL(NAME, SHIFT)                                                   \
    __kernel void NAME(__global const long *prm, GPAP_ROW_PARAMS(st), GPAP_ROW_PARAMS(ab),   \
                       __global const int *rows, __global const int *pairs,                  \
                       __global char *bad)                                                   \
    {                                                                                         \
        const gpap_rows st = GPAP_ROW_SET(st, 0);                                            \
        const gpap_rows ab = GPAP_ROW_SET(ab, 1);                                            \
        const long i = (long)get_global_id(0);                                                \
        if (i >= prm[GPAP_PRM_N0]) return;                                                    \
        const long M = prm[GPAP_PRM_ARG + 0];                                                 \
        const long NW = prm[GPAP_PRM_ARG + 1];                                                \
        const long n_pairs = prm[GPAP_PRM_ARG + 2];                                           \
        const long r = (long)rows[i];                                                         \
        __global const gpap_word *st_row = gpap_word_row(&st, r, M);                          \
        __global const uint *ab_row = gpap_row(&ab, r, NW);                                   \
        const gpap_word SAT_MASK = ((gpap_word)1 << SHIFT) - 1;                               \
        int emptied = 0;                                                                      \
        for (long c = 0; c < M; ++c)                                                          \
            if ((st_row[c] & SAT_MASK) == 0) emptied = 1;                                     \
        for (long j = 0; j < n_pairs; ++j) {                                                  \
            const int na = pairs[2 * j] ^ 1;                                                  \
            const int nb = pairs[2 * j + 1] ^ 1;                                              \
            const uint fa = (ab_row[na >> 5] >> (na & 31)) & 1u;                              \
            const uint fb = (ab_row[nb >> 5] >> (nb & 31)) & 1u;                              \
            if ((fa & fb) != 0u) emptied = 1;                                                 \
        }                                                                                     \
        bad[i] = (char)emptied;                                                               \
    }

GPAP_SOUND_ROWS_KERNEL(GPAP_KEY0(sound_rows), GPAP_SPLIT(prm, 3))

#ifndef GPAP_WORD64
/* helpers.py::var_bits — out (n_rows, n_cols) int8 = 1 iff variable cols[j] is TRUE in row
 * rows[i]. Extent: (n_rows, n_cols). Scalars: n_cols, NW. */
__kernel void gpap_var_bits(__global const long *prm, GPAP_ROW_PARAMS(ab),
                            __global const int *rows, __global const int *cols,
                            __global char *out)
{
    const gpap_rows ab = GPAP_ROW_SET(ab, 0);
    GPAP_GRID_ITEM(prm, i, c0)
    const long n_cols = prm[GPAP_PRM_N1];
    if (i >= prm[GPAP_PRM_N0]) return;
    const long c1 = c0 + prm[GPAP_PRM_CHUNK] < n_cols ? c0 + prm[GPAP_PRM_CHUNK] : n_cols;
    const long NW = prm[GPAP_PRM_ARG + 1];
    __global const uint *ab_row = gpap_row(&ab, (long)rows[i], NW);
    for (long c = c0; c < c1; ++c) {
        const int v = cols[c];
        out[i * n_cols + c] = (char)((ab_row[v >> 4] >> ((v & 15) * 2)) & 1u);
    }
}

/* helpers.py::unpack_rows — out (n_rows, 2N) int8 = the byte-per-literal assignment of the
 * selected rows. Extent: (n_rows, 2N). Scalars: two_n, NW. */
__kernel void gpap_unpack_rows(__global const long *prm, GPAP_ROW_PARAMS(ab),
                               __global const int *rows, __global char *out)
{
    const gpap_rows ab = GPAP_ROW_SET(ab, 0);
    GPAP_GRID_ITEM(prm, i, l0)
    const long two_n = prm[GPAP_PRM_N1];
    if (i >= prm[GPAP_PRM_N0]) return;
    const long l1 = l0 + prm[GPAP_PRM_CHUNK] < two_n ? l0 + prm[GPAP_PRM_CHUNK] : two_n;
    const long NW = prm[GPAP_PRM_ARG + 1];
    __global const uint *ab_row = gpap_row(&ab, (long)rows[i], NW);
    for (long l = l0; l < l1; ++l)
        out[i * two_n + l] = (char)((ab_row[l >> 5] >> (l & 31)) & 1u);
}

/* helpers.py::sum_i8_to — out[0] (int32) = sum(src[0:n]). The first work group does it, with at
 * most GPAP_GROUP_MAX of its items, so any launch shape gives the right sum: each item sums a
 * stride of the array, item 0 adds the partial sums after the barrier. Scalars: n. */
__kernel void gpap_sum_i8_to(__global const long *prm, __global const char *src,
                             __global int *out)
{
    __local int part[GPAP_GROUP_MAX];
    if (get_group_id(0) != 0) return;               /* a whole group returns: no barrier split */
    const long n = prm[GPAP_PRM_ARG + 0];
    const int g = min((int)get_local_size(0), GPAP_GROUP_MAX);
    const int t = (int)get_local_id(0);
    int acc = 0;
    if (t < g) {
        for (long i = t; i < n; i += g) acc += (int)src[i];
        part[t] = acc;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (t == 0) {
        int total = 0;
        for (int j = 0; j < g; ++j) total += part[j];
        out[0] = total;
    }
}

/* helpers.py::sum_i32_acc — acc[0] (int64) += sum(src[0:n]). The first work group, as above:
 * the per-launch work counters accumulate on the device, with no host sync. Scalars: n. */
__kernel void gpap_sum_i32_acc(__global const long *prm, __global const int *src,
                               __global long *acc)
{
    __local long part[GPAP_GROUP_MAX];
    if (get_group_id(0) != 0) return;
    const long n = prm[GPAP_PRM_ARG + 0];
    const int g = min((int)get_local_size(0), GPAP_GROUP_MAX);
    const int t = (int)get_local_id(0);
    long sum = 0;
    if (t < g) {
        for (long i = t; i < n; i += g) sum += (long)src[i];
        part[t] = sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (t == 0) {
        long total = 0;
        for (int j = 0; j < g; ++j) total += part[j];
        acc[0] += total;
    }
}

/* A change of the clauses (helpers.py, "a change of the clauses", which says what a RUN is).
 * A work item covers prm[2] neighbouring items and finds where they start by halving, then
 * walks: the run, or the changed list, of the next item is the same one or a later one. */

/* helpers.py::_below — lo + how many of a[lo..hi-1], which never decrease, are below x. */
int gpap_below(__global const int *a, int lo, int hi, const long x)
{
    while (lo < hi) {
        const int c = lo + (hi - lo) / 2;
        if ((long)a[c] < x) lo = c + 1;
        else hi = c;
    }
    return lo;
}

/* helpers.py::occ_runs — where each run of the new occurrence lists starts. Extent: (n_runs).
 * Scalars: n_runs, at. */
__kernel void gpap_occ_runs(__global const long *prm, __global const int *occ_off,
                            __global const int *occ_mid, __global const int *occ_cls,
                            __global const int *delta, __global int *runs)
{
    const long j = (long)get_global_id(0);
    if (j >= prm[GPAP_PRM_N0]) return;
    const long n = prm[GPAP_PRM_ARG + 0];
    __global const int *q = delta + prm[GPAP_PRM_ARG + 1] + 5 * j;
    const int what = q[0];
    int p = 0;
    if (what > 0) {
        const int lit = q[1];
        const int key = q[2];
        const int mid = occ_mid[lit];
        const int end = occ_off[lit + 1];
        if (what == 1) p = mid;
        else if (what == 2) p = end;
        else if (what == 3) p = mid - 1 - key;
        else {
            p = gpap_below(occ_cls, mid, end, key);
            if (p >= end || occ_cls[p] != key) atomic_or((volatile __global int *)runs + 2 * n, 1);
        }
    }
    const int source = q[4];
    runs[j] = p + q[3];
    runs[n + j] = source >= 0 ? source : p + (what >= 3);
}

/* helpers.py::occ_shift — the new lists' bounds. Extent: (1, 2N + 1). Scalars: two_n, n_lists,
 * at. */
__kernel void gpap_occ_shift(__global const long *prm, __global const int *occ_off,
                             __global const int *occ_mid, __global int *new_off,
                             __global int *new_mid, __global const int *delta)
{
    GPAP_GRID_ITEM(prm, none, l0)
    const long n_l = prm[GPAP_PRM_N1];
    if (none >= prm[GPAP_PRM_N0]) return;
    const long l1 = l0 + prm[GPAP_PRM_CHUNK] < n_l ? l0 + prm[GPAP_PRM_CHUNK] : n_l;
    const long two_n = prm[GPAP_PRM_ARG + 0];
    const int n_lists = (int)prm[GPAP_PRM_ARG + 1];
    __global const int *lists = delta + prm[GPAP_PRM_ARG + 2];
    __global const int *shift = lists + n_lists;
    __global const int *own = shift + n_lists + 1;
    int r = gpap_below(lists, 0, n_lists, l0);           /* changed lists before l */
    for (long l = l0; l < l1; ++l) {
        const int s = shift[r];
        new_off[l] = occ_off[l] + s;
        const int here = r < n_lists && (long)lists[r] == l;
        if (l < two_n) new_mid[l] = occ_mid[l] + s + (here ? own[r] : 0);
        r += here;
    }
}

/* helpers.py::splice — an array with some items out and some in. Extent: (1, the int32 of the
 * new array). Scalars: n_new, n_old, n_runs, runs_at, add_at, gone_at, n_gone, wide. */
__kernel void gpap_splice(__global const long *prm, __global int *dst, __global const int *old,
                          __global const int *delta, __global const int *runs)
{
    GPAP_GRID_ITEM(prm, none, i0)
    const long n_ints = prm[GPAP_PRM_N1];
    if (none >= prm[GPAP_PRM_N0]) return;
    const long i1 = i0 + prm[GPAP_PRM_CHUNK] < n_ints ? i0 + prm[GPAP_PRM_CHUNK] : n_ints;
    const long n_old = prm[GPAP_PRM_ARG + 1];
    const int n_runs = (int)prm[GPAP_PRM_ARG + 2];
    __global const int *start = runs + prm[GPAP_PRM_ARG + 3];
    __global const int *source = start + n_runs;
    __global const int *add = delta + prm[GPAP_PRM_ARG + 4];
    __global const int *gone = delta + prm[GPAP_PRM_ARG + 5];
    const int n_gone = (int)prm[GPAP_PRM_ARG + 6];
    const int wide = (int)prm[GPAP_PRM_ARG + 7];
    const int first_gone = n_gone > 0 ? gone[0] : INT_MAX;
    int r = gpap_below(start, 0, n_runs, (i0 >> wide) + 1) - 1;    /* the item's run */
    long shift = (long)source[r] - start[r];
    long next = r + 1 < n_runs ? (long)start[r + 1] : LONG_MAX;
    for (long i = i0; i < i1; ++i) {
        const long x = i >> wide;
        while (next <= x) {
            ++r;
            shift = (long)source[r] - start[r];
            next = r + 1 < n_runs ? (long)start[r + 1] : LONG_MAX;
        }
        const long f = x + shift;
        const long part = i & ((1L << wide) - 1);
        int v;
        if (f < n_old) {
            v = old[(f << wide) + part];
            if (v > first_gone) v -= gpap_below(gone, 0, n_gone, v);
        } else {
            v = add[((f - n_old) << wide) + part];
        }
        dst[i] = v;
    }
}
#endif /* GPAP_WORD64 */
