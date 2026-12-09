/* The GPU socket: every device operation the engine performs, behind one interface with one
 * plug per GPU library — gpu_cuda.cpp (the CUDA driver API and the Triton kernels, the reference
 * and the fast path) and gpu_opencl.cpp (OpenCL and cpp/kernels/bcp.cl). Nothing above this
 * header names a GPU library, so a new one is one more plug.
 *
 * A kernel is named by its KEY ("fixpoint.s16.w0", the names of cpp/tools/build_kernels.py) and
 * runs over a WORK EXTENT (n0, n1): rows, or rows x columns. Its arguments are listed in the
 * order of the Triton signature. How an extent becomes a launch grid, and how the arguments
 * reach the kernel, is the plug's business: the CUDA plug passes them as they are, the OpenCL
 * plug packs the scalars into a parameter buffer. Both run the same engine code. */
#ifndef GPAP_GPU_API_HPP
#define GPAP_GPU_API_HPP

#include <cstddef>
#include <cstdint>
#include <initializer_list>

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
    /* What `free` is. */
    enum Source : int32_t {
        /* Not a measurement: the device total (OpenCL has no free-memory query), or a guess.
         * GPAP keeps a share of it, or a limit stands in for it. */
        TOTAL = 0,
        /* Measured free device memory (cuMemGetInfo). It already excludes what this device's
         * allocations hold, the engine's own included, so the engine counts back the rows it
         * will reuse. GPAP keeps a safety margin under it. */
        DEVICE = 1,
        /* A host's own count of what it still lets GPAP allocate, its other GPU work and its
         * own transients already deducted: exact, so GPAP keeps no margin under it. Like
         * DEVICE, it excludes what this engine already holds. */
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

/* One open device. Not thread-safe, like the engine that owns it. Every call that can fail
 * returns a gpap_status and leaves the message in gpap_last_error(). */
class Gpu {
  public:
    virtual ~Gpu() = default;

    virtual const char *backend() const = 0;        /* "cuda" | "opencl" */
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
     * take a split one. */
    virtual gpap_status alloc_rows(size_t rows, size_t row_bytes, GpuMem *out) {
        return alloc(rows * row_bytes, out);
    }
    virtual void free(GpuMem m) = 0;
    virtual gpap_status zero(GpuMem m, size_t bytes) = 0;
    virtual gpap_status upload(GpuMem dst, const void *src, size_t bytes) = 0;
    virtual gpap_status download(void *dst, GpuMem src, size_t offset, size_t bytes) = 0;
    virtual gpap_status copy(GpuMem dst, GpuMem src, size_t bytes) = 0;
    /* A device pointer the CALLER owns (the `_dev` entry points), as a buffer of this plug. */
    virtual gpap_status adopt(uintptr_t foreign, GpuMem *out) = 0;

    /* Can this device run the kernel? False for a key the plug does not ship, and for a WAVE
     * kernel on a device that cannot form its work group (the engine then dispatches scalar).
     * Running a missing key is GPAP_ERR_KERNEL with a message naming the plug. */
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
     * this rate (device_clock_hz) before it trusts it. */
    virtual double stated_clock_hz() const { return 0.0; }
};

/* One GPU library: what can be asked of it without an engine. */
struct GpuDriver {
    const char *name;
    gpap_status (*open)(int device, Gpu **out);
    /* Gpu::memory for a device no engine holds (gpap_mem_available). */
    gpap_status (*memory)(int device, GpuMemory *out);
    /* Warps the device keeps resident (the WAVE dispatch's small-batch term); 0 = unknown. */
    int32_t (*resident_warps)(int device);
    /* Whether a watchdog kills the device's long kernels (a display GPU, WSL), so a queued call
     * stops its launches after a slice, or keeps them short where they cannot stop
     * (queue_blocks.hpp). A GPU the plug cannot ask counts as having one: the safe answer,
     * since a launch its watchdog kills loses the device. */
    bool (*kernel_timeout)(int device);
    /* How many devices the library sees; 0, with the error set, where it sees none. */
    int32_t (*count)();
    /* The device's name, total memory, compute units and compute capability (gpap.h,
     * gpap_device_info); free memory is Gpu::memory's, read by gpap_device_info_get. */
    gpap_status (*describe)(int device, gpap_device_info *out);
};

/* The plug new engines get: $GPAP_BACKEND = cuda (the default) or opencl, read on every call
 * so one process can open engines on both. NULL, with the error set, for any other value. */
const GpuDriver *gpu_driver();

/* `g`'s stated clock rate (Gpu::stated_clock_hz) if its clock counts at that rate, else 0,
 * from stamps of its "clock" kernel (runtime.cpp). The device reads its clock between the
 * host's time before a stamp's launch and after its download, and a window is two stamps: the
 * clock passes if it counts the time between the window's reads, which the host bounds however
 * long a launch waited; a window whose bounds are too far apart for that is tried again with a
 * longer gap, up to six. 0 means the device has no clock to stop a launch at, which is safe: a
 * clock that does not count where it should would let a launch a watchdog kills run on.
 * Leaves the last error as it found it. */
double check_clock_hz(Gpu *g);

/* The clock of device `device` of `driver`, as check_clock_hz finds it on `g`, a plug just
 * opened there by gpap_engine_create: checked once per backend, device and process, so only
 * the first engine on the device pays the check, before it holds a buffer, and never inside a
 * call, where the time would count against the call's deadline. One answer for every engine
 * on the device, whatever opened it later. */
double device_clock_hz(const GpuDriver *driver, int device, Gpu *g);

extern const GpuDriver kCudaDriver;      /* gpu_cuda.cpp */
extern const GpuDriver kOpenClDriver;    /* gpu_opencl.cpp */

}  // namespace gpap

#endif /* GPAP_GPU_API_HPP */
