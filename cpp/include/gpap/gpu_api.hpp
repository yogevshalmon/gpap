/* The GPU socket: every device operation the engine performs, behind one interface with one
 * plug per GPU library — gpu_cuda.cpp (the CUDA driver API and the Triton kernels, the reference
 * and the fast path) and gpu_opencl.cpp (OpenCL and cpp/kernels/bcp.cl). Nothing above this
 * header names a GPU library, so a new one is one more plug.
 *
 * A kernel is named by its KEY ("fixpoint.p32.w0", the names of cpp/tools/build_kernels.py) and
 * runs over a WORK EXTENT (n0, n1): rows, or rows x columns. Its arguments are listed in the
 * order of the Triton signature. How an extent becomes a launch grid, and how the arguments
 * reach the kernel, is the plug's business: the CUDA plug passes them as they are, the OpenCL
 * plug packs the scalars into a parameter buffer. Both run the same engine code.
 *
 * The header is public so that a HOST can bring its own plug: implement Gpu over the host's GPU
 * layer and hand it to gpap::engine_create_on (below). A host plug runs the OpenCL kernels,
 * cpp/kernels/bcp.cl, by the launch rules in gpap/opencl_launch.hpp; cpp/examples/host_plug.cpp
 * is a plug that forwards to GPAP's own, and checks this contract. */
#ifndef GPAP_GPU_API_HPP
#define GPAP_GPU_API_HPP

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>

#include "gpap/gpap.h"

namespace gpap {

/* A device buffer, as the plug names it (a CUdeviceptr, a cl_mem). 0 is "no buffer". */
typedef uintptr_t GpuMem;

/* One kernel argument. A buffer with a byte offset is an INPUT VIEW: the kernel may read from
 * that offset on, and must not write through it (a plug is free to hand the kernel a copy). */
struct GpuArg {
    enum Kind { BUF, I32, I64 };
    Kind kind;
    GpuMem mem;
    size_t offset;
    int64_t value;
};
inline GpuArg buf(GpuMem m, size_t offset = 0) { return {GpuArg::BUF, m, offset, 0}; }
inline GpuArg i32(int32_t v) { return {GpuArg::I32, 0, 0, v}; }
inline GpuArg i64(int64_t v) { return {GpuArg::I64, 0, 0, v}; }

/* What a plug reports about the memory the engine may use on its device (cpp/src/memory.cpp
 * sizes from this). Each field's zero is what a plug that knows nothing reports: no total, and
 * `source` TOTAL, so GPAP takes `free` for a guess and keeps a share of it. The exception is
 * `max_buffer`, where zero means the device limits no single buffer: a plug whose device does
 * must say so, or a buffer past it fails at the allocation. */
struct GpuMemory {
    /* What `free` is. Under TOTAL and DEVICE the engine leaves the memory reserve free
     * (GPAP_MEM_RESERVE, 1 GiB by default), on a host's plug too. */
    enum Source : int32_t {
        /* Not a measurement: the device total (OpenCL has no free-memory query), or a guess.
         * GPAP plans on a share of it less the reserve, or a limit stands in for it. */
        TOTAL = 0,
        /* Measured free device memory (cuMemGetInfo). It already excludes what this device's
         * allocations hold, the engine's own included, so the engine counts back the rows it
         * will reuse. GPAP plans on it less the reserve. */
        DEVICE = 1,
        /* A host's own count of what it still lets GPAP allocate, its other GPU work and its
         * own transients already deducted: exact, so GPAP keeps no reserve under it. Like
         * DEVICE, it excludes what this engine already holds. What a host that budgets GPAP's
         * memory reports. */
        GRANT = 2,
    };
    int64_t total = 0;          /* device bytes; 0 = unknown */
    int64_t free = 0;           /* bytes for new allocations, read as `source` says */
    Source source = TOTAL;
    int64_t max_buffer = 0;     /* the largest single buffer; 0 = the device sets no limit */
    /* How many buffers of at most `max_buffer` one ROW BUFFER (Gpu::alloc_rows) may span; 0 or
     * 1 = one. Read only where `max_buffer` is set. */
    int32_t max_pieces = 0;
};

/* One open device. The contract a plug keeps, GPAP's own and a host's alike:
 *   * Calls come one at a time, from the thread that uses the engine owning the plug: a plug
 *     needs no locking of its own, unless it shares state with other plugs.
 *   * No method throws: they run under the extern "C" entry points. A call that can fail
 *     returns a gpap_status and sets the message with gpap::set_error (below), which
 *     gpap_last_error() then returns.
 *   * Every operation takes effect in call order (run, below), whatever the host's queue does.
 * The engine owns its plug and destroys it after freeing every buffer it allocated. A host plug
 * compiles in this class, GpuArg and GpuMemory, so any change to them moves the soname, even a
 * virtual added last with a default (cpp/CMakeLists.txt). */
class Gpu {
  public:
    virtual ~Gpu() = default;

    /* The engine reports it (gpap_engine_backend). GPAP's own plugs: "cuda", "opencl"; a host
     * plug may use any name. */
    virtual const char *backend() const = 0;
    virtual const char *device_name() const = 0;
    /* Make this device the calling thread's target; every public entry point calls it first. */
    virtual gpap_status make_current() = 0;
    /* What memory the device can give the engine now (GpuMemory). */
    virtual gpap_status memory(GpuMemory *out) = 0;

    virtual gpap_status alloc(size_t bytes, GpuMem *out) = 0;
    /* A ROW BUFFER: `rows` rows of `row_bytes` each, row r at byte r * row_bytes, as from
     * alloc. A plug whose device limits one buffer may hold it in up to GpuMemory::max_pieces
     * buffers of whole rows; it is still one GpuMem to every other call, and its kernels find a
     * row's piece (the OpenCL plug and bcp.cl). A transfer on one (zero, upload, download, copy)
     * stays inside one piece, so the engine moves its bytes a row at a time: the OpenCL plug
     * refuses a range across two pieces. Only a kernel argument written for a row buffer may
     * take a split one. A plug that keeps this default holds every row buffer in one buffer. */
    virtual gpap_status alloc_rows(size_t rows, size_t row_bytes, GpuMem *out) {
        return alloc(rows * row_bytes, out);
    }
    /* May come while launches that use `m` are still queued: the plug keeps the memory alive
     * until they are done (OpenCL's reference counting does). */
    virtual void free(GpuMem m) = 0;
    virtual gpap_status zero(GpuMem m, size_t bytes) = 0;
    /* Has read all of `src` when it returns: the engine uploads from temporaries. */
    virtual gpap_status upload(GpuMem dst, const void *src, size_t bytes) = 0;
    virtual gpap_status download(void *dst, GpuMem src, size_t offset, size_t bytes) = 0;
    virtual gpap_status copy(GpuMem dst, GpuMem src, size_t bytes) = 0;
    /* A device pointer the CALLER owns (the `_dev` entry points), as a buffer of this plug. */
    virtual gpap_status adopt(uintptr_t foreign, GpuMem *out) = 0;

    /* Can this device run the kernel? False for a key the plug does not ship, and for a WAVE
     * kernel on a device that cannot form its work group (the engine then dispatches scalar).
     * Running a missing key is GPAP_ERR_KERNEL with a message naming the plug. A host plug
     * running bcp.cl answers by opencl_launch.hpp (kernel_available). The engine takes an
     * older path where a plug lacks a queue, probe or rebase kernel, or one of those that change
     * a formula's clauses (occ_runs, occ_shift, splice); sampling needs the trajectory, which
     * only the CUDA plug has. A plug with a reason for a "no" (a program its device does not
     * compile) may leave it as the last error, which an engine's creation reports. */
    virtual bool has_kernel(const char *key) const = 0;
    /* Run kernel `key` over the extent (n0, n1); an empty extent is a no-op. Asynchronous.
     * Every operation of a Gpu takes effect in call order: a run sees every earlier upload,
     * zero, copy and run; a download returns once `dst` holds what they left. */
    virtual gpap_status run(const char *key, int64_t n0, int64_t n1,
                            std::initializer_list<GpuArg> args) = 0;
    /* The rate, in ticks a second, at which the device's clock counts by its specification:
     * the clock a queued launch reads before each claim and the "clock" kernel stamps (issue
     * 94; QueuedCall maps its deadlines onto it). 0 = none, and then no queued launch stops
     * early. Only a clock whose rate is stated counts: one whose rate would have to be measured
     * is none, since the measurement's error would carry into every deadline (issue 100). A
     * plug with a clock ships the "clock" kernel and the queued kernels built to stop
     * (queue_stop, probe_stop) beside the plain ones. The core checks that the clock counts at
     * this rate before it trusts it. */
    virtual double stated_clock_hz() const { return 0.0; }

    /* Warps the device keeps resident: the WAVE dispatch's small-batch term (dispatch_wave) and
     * the default batch cap. 0 = unknown, which keeps formulas under the WAVE clause threshold
     * on the scalar kernel. */
    virtual int32_t resident_warps() const { return 0; }
    /* Whether a watchdog kills the device's long kernels (a display GPU, WSL), so a queued call
     * stops its launches after a slice, or keeps them short where they cannot stop. A plug that
     * cannot tell keeps the default, the safe answer: a launch its watchdog kills loses the
     * device. */
    virtual bool kernel_timeout() const { return true; }
};

/* An engine on a device the CALLER opened: gpap_engine_create with `gpu` in place of the plug
 * $GPAP_BACKEND would open (opts->device is ignored). The engine owns `gpu` from here on, and
 * frees it on any failure too, setting *out to NULL. A NULL f, gpu or out is GPAP_ERR_ARG. Its
 * memory is the host's to count: it is on no ledger of GPAP's, so neither a memory limit nor
 * gpap_set_mem_reserve reaches it, gpap_mem_held does not count it, and it does not see the
 * process's other engines. A host that runs several engines on one device reports a GRANT. The
 * engine sizes its batches by what gpu->memory() reports: a GRANT as it is, DEVICE or TOTAL less
 * the reserve GPAP_MEM_RESERVE sets (1 GiB by default). The C++ wrapper (gpap.hpp) cannot hold
 * such an engine: use the C API on it. */
gpap_status engine_create_on(const gpap_formula *f, const gpap_engine_options *opts,
                             std::unique_ptr<Gpu> gpu, gpap_engine **out);

/* GPAP's own plug for `backend` ("cuda" or "opencl"; NULL or "" = $GPAP_BACKEND, as
 * gpap_engine_create) on device ordinal `device`: for a host that wraps it, or hands it to
 * engine_create_on, whose engine is a host's all the same: it does not join GPAP's ledger for
 * the device. GPAP_ERR_ARG, with the message set, for a backend this libgpap does not have (a
 * build without CUDA has opencl only). */
gpap_status open_gpu(const char *backend, int device, std::unique_ptr<Gpu> *out);

#if defined(__GNUC__) || defined(__clang__)
#define GPAP_PRINTF_LIKE(fmt, first) __attribute__((format(printf, fmt, first)))
#else
#define GPAP_PRINTF_LIKE(fmt, first)
#endif

/* Set the message gpap_last_error() returns on the calling thread (printf format): how a plug
 * that returns a failed status says why. */
void set_error(const char *fmt, ...) GPAP_PRINTF_LIKE(1, 2);

}  // namespace gpap

#endif /* GPAP_GPU_API_HPP */
