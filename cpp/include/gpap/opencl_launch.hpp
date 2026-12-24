/* How cpp/kernels/bcp.cl is launched: THE launch rules of GPAP's OpenCL kernels, shared by
 * GPAP's own OpenCL plug (cpp/src/gpu_opencl.cpp) and any host plug that runs bcp.cl through
 * its own GPU layer (gpu_api.hpp). Header-only, and no OpenCL dependency.
 *
 * To run a kernel KEY over a work extent (n0, n1) with Gpu::run's argument list, a plug:
 *   1. calls the kernel function function_name(key): "gpap_" + key with '.' as '_', in the
 *      program that defines it (Spec::word: a .p64 key in the one compiled with GPAP_WORD64);
 *   2. passes as argument 0 a read-only buffer holding param_block(spec, n0, n1, args): the
 *      extent, the spec's chunk, the rows per piece of each row-buffer argument, then every
 *      scalar argument in order, all as int64 (the layout at the top of bcp.cl);
 *   3. passes every buffer argument, in order, as arguments 1, 2, ...: a "no buffer" (0) as any
 *      small buffer, and a buffer with an offset as a copy of it from that offset on (an input
 *      view, gpu_api.hpp). A row-buffer argument (Spec::rows) of a program compiled for P
 *      pieces is P arguments, its pieces padded with any small buffer;
 *   4. enqueues a one-dimensional range of launch(spec, n0, n1, max_group).global work items in
 *      groups of .local, where max_group is the device's largest work group.
 *
 * A HOST PLUG can keep it simple: compile bcp.cl as it is (it defaults to one piece, no clock
 * and the int32 packed word), keep Gpu::alloc_rows' default (every row buffer one buffer),
 * state no clock, and answer has_kernel by kernel_available. Then every row buffer is one
 * argument, param_block's short form fills its slots, and a formula that needs the int64 word
 * is refused when its engine is created. A host plug compiles all of this in, so any change
 * here moves the soname (cpp/CMakeLists.txt). */
#ifndef GPAP_OPENCL_LAUNCH_HPP
#define GPAP_OPENCL_LAUNCH_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

#include "gpap/gpu_api.hpp"

namespace gpap {
namespace opencl {

/* How a work extent (n0, n1) becomes a launch. Always one-dimensional: an OpenCL built over
 * CUDA (PoCL's driver) limits every dimension but the first to 65,535 work groups, and a batch
 * has more rows than that. */
enum Shape {
    ROWS,    /* one work item per element of axis 0 */
    GRID,    /* one work item per (row, block of `chunk` columns), numbered row * blocks + block */
    GROUP,   /* a single work group, whatever the extent (the two reductions) */
    LANES    /* a work group of `chunk` items per element of axis 0, numbered row * chunk + lane */
};

/* Which of bcp.cl's programs defines a kernel (bcp.cl, "the packed word"). A kernel that
 * reads a packed word exists once per word type, under the two tags of its key: .p32 in the
 * program compiled as the file is, .p64 in the one compiled with -D GPAP_WORD64. Every other
 * kernel is the first program's alone. An int64 WAVE kernel updates its word with a 64-bit
 * atomic, an extension: it exists where the program was also given -D GPAP_WORD64_ATOMICS. */
enum Word { W32, W64, W64_ATOMIC };

/* What a device has of the int64 program: none (a plug that compiles bcp.cl once, as it is),
 * the program, or the program with its WAVE kernels. */
enum Word64 { NO_WORD64 = 0, WORD64 = 1, WORD64_ATOMICS = 2 };

struct Spec {
    const char *key;
    Shape shape;
    int chunk;
    uint32_t rows;                       /* its row-buffer arguments (rows_at) */
    bool clocked = false;                /* compiled only with a clock (bcp.cl, GPAP_HAS_CLOCK) */
    Word word = W32;                     /* the program that defines it */
};

struct Launch {
    size_t global;   /* work items, a multiple of `local` */
    size_t local;    /* work items per group */
};

/* Everything below is hidden: libgpap and every host plug that includes this header keep their
 * own copy, and the library exports none. An exported one is bound once per process (the kernel
 * list as a unique symbol, a function as a weak one), so a host built against another release's
 * header would replace the library's own (tests/repo/test_exports.py). The types above stay
 * visible: they hold no symbol, and GCC warns on a host class with a field of a hidden type.
 * The constants are inline variables, so the inline functions that use them name one entity in
 * every translation unit (the one-definition rule). */
#if defined(__GNUC__)
#pragma GCC visibility push(hidden)
#endif

inline constexpr int kWaveW = 32;           /* GPAP_WAVE_W in bcp.cl: the lanes of a WAVE row */

/* Which BUFFER arguments of a kernel are row buffers, as a mask of their positions among its
 * buffer arguments (prm not counted): the ones bcp.cl declares with GPAP_ROW_PARAMS, in order,
 * each taking the next rows-per-piece slot prm[3 + j]. At most kRowSlots (row_marks_fit). */
constexpr uint32_t rows_at(std::initializer_list<int> positions) {
    uint32_t m = 0;
    for (int p : positions) m |= 1u << p;
    return m;
}
inline constexpr uint32_t kNoRows = 0;
inline constexpr uint32_t kFixRows = rows_at({0, 1, 8});    /* st, ab, ..., trail */
inline constexpr uint32_t kCleanRows = rows_at({0, 1, 9});  /* st, ab, ..., init, trail */
inline constexpr uint32_t kQueueRows = rows_at({0, 1, 8});  /* st, ab, ..., ab_init, trail; the
                                                             * probe and vivify kernels' too */
inline constexpr uint32_t kFirstRows = rows_at({0});        /* bcast_rows' dst, or ab */
inline constexpr uint32_t kSoundRows = rows_at({0, 1});     /* st, ab */
inline constexpr uint32_t kRebaseRows = rows_at({0, 1, 2}); /* st, ab, trail (the fold's: row 0) */
inline constexpr int kRowSlots = 3;                         /* prm[3], prm[4], prm[5] in bcp.cl */
/* At most 16 pieces: GPAP_PIECES' bound in bcp.cl. */
inline constexpr int kMaxPieces = 16;
/* The pointer arguments of the widest kernel besides its row buffers: the queue's (or the
 * probe kernel's) ten other buffers and its parameter block. */
inline constexpr int kOtherArgs = 11;
/* Rows per piece of a row buffer in one piece: every row is in piece 0. */
inline constexpr int64_t kOnePiece = (int64_t)1 << 62;

/* THE list of kernels bcp.cl defines, as `gpap_<key with . as _>`. A key missing here is a
 * kernel the OpenCL backend does not have: the trajectory. A key's second part names the packed
 * word's layout (Word, above); a .p32 kernel takes the word's split as its last scalar, and a
 * .p64 kernel is passed it and does not read it.
 * A scalar kernel (.w0) runs a row on one work item, a WAVE one (.w1) on a work group of
 * kWaveW. A row per work item, not per warp, because the scalar kernel is dispatched on
 * small formulas, where a warp per row loses (docs/findings/OPENCL_FINDINGS.md §9). The fold's
 * rebase runs a row on a work group of kWaveW whatever the queue's kernel, as Triton runs it.
 * bcast_rows copies 4 columns per work item (measured: §8). */
inline constexpr Spec kSpecs[] = {
    {"fixpoint.p32.w0", ROWS, 1, kFixRows},
    {"fixpoint.p32.w1", LANES, kWaveW, kFixRows},
    {"fixpoint_clean.p32.w0", ROWS, 1, kCleanRows},
    {"fixpoint_clean.p32.w1", LANES, kWaveW, kCleanRows},
    {"queue.p32.w0", ROWS, 1, kQueueRows},
    {"queue.p32.w1", LANES, kWaveW, kQueueRows},
    {"probe.p32.w0", ROWS, 1, kQueueRows},
    {"probe.p32.w1", LANES, kWaveW, kQueueRows},
    {"queue_stop.p32.w0", ROWS, 1, kQueueRows, true},
    {"queue_stop.p32.w1", LANES, kWaveW, kQueueRows, true},
    {"probe_stop.p32.w0", ROWS, 1, kQueueRows, true},
    {"probe_stop.p32.w1", LANES, kWaveW, kQueueRows, true},
    {"vivify.p32.w0", ROWS, 1, kQueueRows},
    {"vivify.p32.w1", LANES, kWaveW, kQueueRows},
    {"vivify_win.p32.w0", ROWS, 1, kQueueRows},
    {"vivify_win.p32.w1", LANES, kWaveW, kQueueRows},
    {"vivify_prefix.p32.w0", ROWS, 1, kQueueRows},
    {"vivify_prefix.p32.w1", LANES, kWaveW, kQueueRows},
    {"vivify_stop.p32.w0", ROWS, 1, kQueueRows, true},
    {"vivify_stop.p32.w1", LANES, kWaveW, kQueueRows, true},
    {"vivify_win_stop.p32.w0", ROWS, 1, kQueueRows, true},
    {"vivify_win_stop.p32.w1", LANES, kWaveW, kQueueRows, true},
    {"vivify_prefix_stop.p32.w0", ROWS, 1, kQueueRows, true},
    {"vivify_prefix_stop.p32.w1", LANES, kWaveW, kQueueRows, true},
    {"rebase.p32", LANES, kWaveW, kRebaseRows},
    {"sound_rows.p32", ROWS, 1, kSoundRows},
    {"fixpoint.p64.w0", ROWS, 1, kFixRows, false, W64},
    {"fixpoint.p64.w1", LANES, kWaveW, kFixRows, false, W64_ATOMIC},
    {"fixpoint_clean.p64.w0", ROWS, 1, kCleanRows, false, W64},
    {"fixpoint_clean.p64.w1", LANES, kWaveW, kCleanRows, false, W64_ATOMIC},
    {"queue.p64.w0", ROWS, 1, kQueueRows, false, W64},
    {"queue.p64.w1", LANES, kWaveW, kQueueRows, false, W64_ATOMIC},
    {"probe.p64.w0", ROWS, 1, kQueueRows, false, W64},
    {"probe.p64.w1", LANES, kWaveW, kQueueRows, false, W64_ATOMIC},
    {"queue_stop.p64.w0", ROWS, 1, kQueueRows, true, W64},
    {"queue_stop.p64.w1", LANES, kWaveW, kQueueRows, true, W64_ATOMIC},
    {"probe_stop.p64.w0", ROWS, 1, kQueueRows, true, W64},
    {"probe_stop.p64.w1", LANES, kWaveW, kQueueRows, true, W64_ATOMIC},
    {"vivify.p64.w0", ROWS, 1, kQueueRows, false, W64},
    {"vivify.p64.w1", LANES, kWaveW, kQueueRows, false, W64_ATOMIC},
    {"vivify_win.p64.w0", ROWS, 1, kQueueRows, false, W64},
    {"vivify_win.p64.w1", LANES, kWaveW, kQueueRows, false, W64_ATOMIC},
    {"vivify_prefix.p64.w0", ROWS, 1, kQueueRows, false, W64},
    {"vivify_prefix.p64.w1", LANES, kWaveW, kQueueRows, false, W64_ATOMIC},
    {"vivify_stop.p64.w0", ROWS, 1, kQueueRows, true, W64},
    {"vivify_stop.p64.w1", LANES, kWaveW, kQueueRows, true, W64_ATOMIC},
    {"vivify_win_stop.p64.w0", ROWS, 1, kQueueRows, true, W64},
    {"vivify_win_stop.p64.w1", LANES, kWaveW, kQueueRows, true, W64_ATOMIC},
    {"vivify_prefix_stop.p64.w0", ROWS, 1, kQueueRows, true, W64},
    {"vivify_prefix_stop.p64.w1", LANES, kWaveW, kQueueRows, true, W64_ATOMIC},
    {"rebase.p64", LANES, kWaveW, kRebaseRows, false, W64},
    {"sound_rows.p64", ROWS, 1, kSoundRows, false, W64},
    {"clock", ROWS, 1, kNoRows, true},
    {"bcast_rows", GRID, 4, kFirstRows},
    {"fill_i8", ROWS, 1, kNoRows},
    {"complete_mask", ROWS, 1, kFirstRows},
    {"var_bits", GRID, 64, kFirstRows},
    {"unpack_rows", GRID, 64, kFirstRows},
    {"sum_i8_to", GROUP, 1, kNoRows},
    {"sum_i32_acc", GROUP, 1, kNoRows},
    {"occ_runs", ROWS, 1, kNoRows},
    {"occ_shift", GRID, 64, kNoRows},
    {"splice", GRID, 64, kNoRows},
};

/* param_block fills prm[3 + j] for a kernel's j-th row buffer, and the block has kRowSlots of
 * them: a fourth would write a scalar's slot. tests/engine/test_opencl_backend.py ties the
 * constants here to bcp.cl's. */
constexpr bool row_marks_fit() {
    for (const Spec &s : kSpecs) {
        int n = 0;
        for (uint32_t m = s.rows; m; m &= m - 1) ++n;
        if (n > kRowSlots) return false;
    }
    return true;
}
static_assert(row_marks_fit(), "a kernel marks more row buffers than the block has slots");

inline constexpr size_t kGroup = 64;        /* work-group size of the ROWS and GRID kernels (the
                                             * size made no difference: §8) */
inline constexpr size_t kReduceGroup = 256; /* GPAP_GROUP_MAX in bcp.cl */

/* The spec of `key`, or NULL for a key bcp.cl does not define. */
inline const Spec *find_spec(const char *key) {
    for (const Spec &s : kSpecs)
        if (std::strcmp(key, s.key) == 0) return &s;
    return nullptr;
}

/* Can a device whose largest work group is `max_group`, and which has a clock bcp.cl reads or
 * not, run the kernel? A WAVE kernel needs a work group of kWaveW items (a device that cannot
 * form one dispatches scalar instead); the clock stamp and the queued kernels built to stop
 * exist only where bcp.cl was compiled with a clock; and a .p64 kernel exists where the plug
 * compiled the int64 program (`word64`), its WAVE kernels where that had its atomics. An
 * engine whose formula needs the int64 word is refused on a device without the program; on one
 * without the atomics it runs as on a device that cannot form a WAVE group. */
inline bool fits(const Spec &s, size_t max_group, bool has_clock = false,
                 Word64 word64 = NO_WORD64) {
    if (s.clocked && !has_clock) return false;
    if (s.word == W64 && word64 < WORD64) return false;
    if (s.word == W64_ATOMIC && word64 < WORD64_ATOMICS) return false;
    return !(s.shape == LANES && (size_t)s.chunk > max_group);
}

/* Gpu::has_kernel for a plug that runs bcp.cl: a key it defines, and fits. */
inline bool kernel_available(const char *key, size_t max_group, bool has_clock = false,
                             Word64 word64 = NO_WORD64) {
    const Spec *s = find_spec(key);
    return s && fits(*s, max_group, has_clock, word64);
}

/* The kernel function bcp.cl defines for `key`. */
inline std::string function_name(const char *key) {
    std::string fn = std::string("gpap_") + key;
    std::replace(fn.begin(), fn.end(), '.', '_');
    return fn;
}

/* Argument 0 of every kernel: the extent, the chunk, the rows per piece of each row-buffer
 * argument in order (`rows_per_piece(mem)`: kOnePiece for a buffer held whole; unused slots 0),
 * then the scalars of `args` in order. */
template <class RowsPerPiece>
inline std::vector<int64_t> param_block(const Spec &s, int64_t n0, int64_t n1,
                                        std::initializer_list<GpuArg> args,
                                        RowsPerPiece rows_per_piece) {
    std::vector<int64_t> values = {n0, n1, s.chunk};
    values.resize(3 + kRowSlots, 0);
    int pos = 0, row_slot = 0;
    for (const GpuArg &a : args) {
        if (a.kind != GpuArg::BUF) continue;
        if (s.rows & (1u << pos)) values[3 + row_slot++] = rows_per_piece(a.mem);
        ++pos;
    }
    for (const GpuArg &a : args)
        if (a.kind != GpuArg::BUF) values.push_back(a.value);
    return values;
}

/* The same, for a plug that holds every row buffer whole. */
inline std::vector<int64_t> param_block(const Spec &s, int64_t n0, int64_t n1,
                                        std::initializer_list<GpuArg> args) {
    return param_block(s, n0, n1, args, [](GpuMem) { return kOnePiece; });
}

/* Is buffer argument `pos` (counted among the buffer arguments) of the kernel a row buffer? */
inline bool is_row_arg(const Spec &s, int pos) { return (s.rows & (1u << pos)) != 0; }

/* The one-dimensional launch of a non-empty extent (n0, n1 >= 1). */
inline Launch launch(const Spec &s, int64_t n0, int64_t n1, size_t max_group) {
    const auto round_up = [](size_t n, size_t to) { return (n + to - 1) / to * to; };
    const size_t group = std::min(kGroup, max_group);
    switch (s.shape) {
    case LANES:                                    /* a group per row */
        return {(size_t)n0 * (size_t)s.chunk, (size_t)s.chunk};
    case ROWS:
        return {round_up((size_t)n0, group), group};
    case GRID: {
        const size_t blocks = ((size_t)n1 + s.chunk - 1) / s.chunk;
        return {round_up((size_t)n0 * blocks, group), group};
    }
    case GROUP:
    default: {
        const size_t reduce = std::min(kReduceGroup, max_group);
        return {reduce, reduce};
    }
    }
}

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

}  // namespace opencl
}  // namespace gpap

#endif /* GPAP_OPENCL_LAUNCH_HPP */
