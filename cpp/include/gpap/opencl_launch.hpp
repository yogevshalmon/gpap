/* How cpp/kernels/bcp.cl is launched: THE launch rules of GPAP's OpenCL kernels, shared by
 * GPAP's own OpenCL plug (cpp/src/gpu_opencl.cpp) and any host plug that runs bcp.cl through
 * its own GPU layer (gpu_api.hpp). Header-only, and no OpenCL dependency.
 *
 * To run a kernel KEY over a work extent (n0, n1) with Gpu::run's argument list, a plug:
 *   1. calls the kernel function function_name(key): "gpap_" + key with '.' as '_';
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
 * A HOST PLUG can keep it simple: compile bcp.cl as it is (it defaults to one piece and no
 * clock), keep Gpu::alloc_rows' default (every row buffer one buffer), state no clock, and
 * answer has_kernel by kernel_available. Then every row buffer is one argument, and
 * param_block's short form fills its slots. A host plug compiles all of this in, so any change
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

struct Spec {
    const char *key;
    Shape shape;
    int chunk;
    uint32_t rows;                       /* its row-buffer arguments (rows_at) */
    bool clocked = false;                /* compiled only with a clock (bcp.cl, GPAP_HAS_CLOCK) */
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
 * kernel the OpenCL backend does not have: the trajectory.
 * A scalar kernel (.w0) runs a row on one work item, a WAVE one (.w1) on a work group of
 * kWaveW. A row per work item, not per warp, because the scalar kernel is dispatched on
 * small formulas, where a warp per row loses (docs/findings/OPENCL_FINDINGS.md §9). The fold's
 * rebase runs a row on a work group of kWaveW whatever the queue's kernel, as Triton runs it.
 * bcast_rows copies 4 columns per work item (measured: §8). */
inline constexpr Spec kSpecs[] = {
    {"fixpoint.s16.w0", ROWS, 1, kFixRows},
    {"fixpoint.s8.w0", ROWS, 1, kFixRows},
    {"fixpoint_clean.s16.w0", ROWS, 1, kCleanRows},
    {"fixpoint_clean.s8.w0", ROWS, 1, kCleanRows},
    {"fixpoint.s16.w1", LANES, kWaveW, kFixRows},
    {"fixpoint.s8.w1", LANES, kWaveW, kFixRows},
    {"fixpoint_clean.s16.w1", LANES, kWaveW, kCleanRows},
    {"fixpoint_clean.s8.w1", LANES, kWaveW, kCleanRows},
    {"queue.s16.w0", ROWS, 1, kQueueRows},
    {"queue.s8.w0", ROWS, 1, kQueueRows},
    {"queue.s16.w1", LANES, kWaveW, kQueueRows},
    {"queue.s8.w1", LANES, kWaveW, kQueueRows},
    {"probe.s16.w0", ROWS, 1, kQueueRows},
    {"probe.s8.w0", ROWS, 1, kQueueRows},
    {"probe.s16.w1", LANES, kWaveW, kQueueRows},
    {"probe.s8.w1", LANES, kWaveW, kQueueRows},
    {"queue_stop.s16.w0", ROWS, 1, kQueueRows, true},
    {"queue_stop.s8.w0", ROWS, 1, kQueueRows, true},
    {"queue_stop.s16.w1", LANES, kWaveW, kQueueRows, true},
    {"queue_stop.s8.w1", LANES, kWaveW, kQueueRows, true},
    {"probe_stop.s16.w0", ROWS, 1, kQueueRows, true},
    {"probe_stop.s8.w0", ROWS, 1, kQueueRows, true},
    {"probe_stop.s16.w1", LANES, kWaveW, kQueueRows, true},
    {"probe_stop.s8.w1", LANES, kWaveW, kQueueRows, true},
    {"vivify.s16.w0", ROWS, 1, kQueueRows},
    {"vivify.s8.w0", ROWS, 1, kQueueRows},
    {"vivify.s16.w1", LANES, kWaveW, kQueueRows},
    {"vivify.s8.w1", LANES, kWaveW, kQueueRows},
    {"vivify_win.s16.w0", ROWS, 1, kQueueRows},
    {"vivify_win.s8.w0", ROWS, 1, kQueueRows},
    {"vivify_win.s16.w1", LANES, kWaveW, kQueueRows},
    {"vivify_win.s8.w1", LANES, kWaveW, kQueueRows},
    {"vivify_prefix.s16.w0", ROWS, 1, kQueueRows},
    {"vivify_prefix.s8.w0", ROWS, 1, kQueueRows},
    {"vivify_prefix.s16.w1", LANES, kWaveW, kQueueRows},
    {"vivify_prefix.s8.w1", LANES, kWaveW, kQueueRows},
    {"vivify_stop.s16.w0", ROWS, 1, kQueueRows, true},
    {"vivify_stop.s8.w0", ROWS, 1, kQueueRows, true},
    {"vivify_stop.s16.w1", LANES, kWaveW, kQueueRows, true},
    {"vivify_stop.s8.w1", LANES, kWaveW, kQueueRows, true},
    {"vivify_win_stop.s16.w0", ROWS, 1, kQueueRows, true},
    {"vivify_win_stop.s8.w0", ROWS, 1, kQueueRows, true},
    {"vivify_win_stop.s16.w1", LANES, kWaveW, kQueueRows, true},
    {"vivify_win_stop.s8.w1", LANES, kWaveW, kQueueRows, true},
    {"vivify_prefix_stop.s16.w0", ROWS, 1, kQueueRows, true},
    {"vivify_prefix_stop.s8.w0", ROWS, 1, kQueueRows, true},
    {"vivify_prefix_stop.s16.w1", LANES, kWaveW, kQueueRows, true},
    {"vivify_prefix_stop.s8.w1", LANES, kWaveW, kQueueRows, true},
    {"rebase", LANES, kWaveW, kRebaseRows},
    {"clock", ROWS, 1, kNoRows, true},
    {"bcast_rows", GRID, 4, kFirstRows},
    {"fill_i8", ROWS, 1, kNoRows},
    {"complete_mask", ROWS, 1, kFirstRows},
    {"sound_rows.s16", ROWS, 1, kSoundRows},
    {"sound_rows.s8", ROWS, 1, kSoundRows},
    {"var_bits", GRID, 64, kFirstRows},
    {"unpack_rows", GRID, 64, kFirstRows},
    {"sum_i8_to", GROUP, 1, kNoRows},
    {"sum_i32_acc", GROUP, 1, kNoRows},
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
 * exist only where bcp.cl was compiled with a clock. */
inline bool fits(const Spec &s, size_t max_group, bool has_clock = false) {
    if (s.clocked && !has_clock) return false;
    return !(s.shape == LANES && (size_t)s.chunk > max_group);
}

/* Gpu::has_kernel for a plug that runs bcp.cl: a key it defines, and fits. */
inline bool kernel_available(const char *key, size_t max_group, bool has_clock = false) {
    const Spec *s = find_spec(key);
    return s && fits(*s, max_group, has_clock);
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
