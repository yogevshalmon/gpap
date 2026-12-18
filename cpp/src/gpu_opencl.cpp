/* The OpenCL plug of the GPU socket (gpu_api.hpp): cpp/kernels/bcp.cl on any OpenCL device.
 *
 * No build dependency: the OpenCL library is opened at run time (dlopen), and the few types,
 * constants and entry points used are declared below, from the Khronos OpenCL 1.2 C API, whose
 * ABI is fixed. A machine without OpenCL builds and runs libgpap as before; asking for this
 * backend there is an error that says what is missing.
 *
 * What the plug owns, so that bcp.cl and the engine stay ignorant of each other:
 *   * the kernel list and how a work extent becomes a launch: gpap/opencl_launch.hpp, which
 *     host plugs that run bcp.cl through their own GPU layer share;
 *   * the parameter block: scalars go into a small buffer, buffers follow in order (the
 *     layout is documented at the top of bcp.cl);
 *   * one context and its compiled programs per device, shared by every engine in the process
 *     and kept until it exits — compiling takes seconds, creating an engine must not;
 *   * ROW BUFFERS IN PIECES (Gpu::alloc_rows): a device limits one buffer's size, so a row
 *     buffer past it is held in up to `pieces` buffers of whole rows, behind one handle that
 *     every call here resolves, and a kernel argument marked as a row buffer in kSpecs is passed
 *     as its pieces (bcp.cl, "A ROW BUFFER MAY COME IN PIECES"). bcp.cl is compiled for one
 *     piece and, on a device that takes more, for its pieces too, both when the device is first
 *     opened. A launch whose row buffers are each one buffer runs the first, whose compiled code
 *     was checked to be the kernels' before the split (docs/findings/OPENCL_FINDINGS.md §18).
 *     Where the second fails to compile, the device takes one piece, its batch is bounded by
 *     one buffer as before, and a row buffer refused for that says why (pieces_error);
 *   * THE DEVICE CLOCK a queued launch stops at (bcp.cl, "the device clock"): bcp.cl is compiled
 *     with NVIDIA's `%globaltimer` (inline PTX) on NVIDIA's driver and with no clock elsewhere,
 *     since gpap uses a clock only where its rate is stated (issue 100), and a device whose
 *     compiler refuses the clock runs without one. The stamp kernel "clock", and the queued
 *     kernels built to stop (the `_stop` keys), exist only where a clock does, and
 *     stated_clock_hz() says its rate;
 *   * THE INT64 PACKED WORD (bcp.cl, "the packed word"): the kernels that read a packed word
 *     are compiled a second time for it, as a second pair of programs, the first time an
 *     engine asks for one of them, which is when it is created (engine_init). Most formulas
 *     never need them, and a compile takes seconds. Their WAVE kernels need 64-bit atomics, an
 *     extension: a device that does not list it has no int64 WAVE kernel, and runs that word as
 *     a device that cannot form a WAVE work group runs any (scalar, and in chunks: the queue
 *     runs WAVE). */
#include "gpap_internal.hpp"
#include "gpap/opencl_launch.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
#if defined(__linux__) || defined(__APPLE__)
#include <dlfcn.h>
#define GPAP_HAVE_DLOPEN 1
#endif

extern "C" {
extern const char gpap_cl_source[];          /* cpp/kernels/bcp.cl, embedded by CMake */
extern const size_t gpap_cl_source_len;
}

namespace gpap {
namespace {

/* ------------------------------------------------------------------ the OpenCL C API we use */

typedef int32_t cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;
typedef cl_uint cl_bool;
typedef cl_ulong cl_bitfield;
typedef struct _cl_platform_id *cl_platform_id;
typedef struct _cl_device_id *cl_device_id;
typedef struct _cl_context *cl_context;
typedef struct _cl_command_queue *cl_command_queue;
typedef struct _cl_mem *cl_mem;
typedef struct _cl_program *cl_program;
typedef struct _cl_kernel *cl_kernel;
typedef struct _cl_event *cl_event;

constexpr cl_int CL_SUCCESS = 0;
constexpr cl_int CL_MEM_OBJECT_ALLOCATION_FAILURE = -4;
constexpr cl_int CL_OUT_OF_RESOURCES = -5;
constexpr cl_bool CL_TRUE = 1;
constexpr cl_bitfield CL_DEVICE_TYPE_GPU = 1u << 2;
constexpr cl_bitfield CL_DEVICE_TYPE_ALL = 0xFFFFFFFFu;
constexpr cl_uint CL_DEVICE_TYPE = 0x1000;
constexpr cl_uint CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002;
constexpr cl_uint CL_DEVICE_MAX_WORK_GROUP_SIZE = 0x1004;
constexpr cl_uint CL_DEVICE_MAX_MEM_ALLOC_SIZE = 0x1010;
constexpr cl_uint CL_DEVICE_MAX_PARAMETER_SIZE = 0x1017;
constexpr cl_uint CL_DEVICE_GLOBAL_MEM_SIZE = 0x101F;
constexpr cl_uint CL_DEVICE_NAME = 0x102B;
constexpr cl_uint CL_DEVICE_VERSION = 0x102F;
constexpr cl_uint CL_DEVICE_EXTENSIONS = 0x1030;
constexpr cl_uint CL_DEVICE_KERNEL_EXEC_TIMEOUT_NV = 0x4005;   /* cl_nv_device_attribute_query */
constexpr cl_bitfield CL_MEM_READ_WRITE = 1u << 0;
constexpr cl_bitfield CL_MEM_READ_ONLY = 1u << 2;
constexpr cl_bitfield CL_MEM_COPY_HOST_PTR = 1u << 5;
constexpr cl_uint CL_MEM_SIZE = 0x1102;
constexpr cl_uint CL_PROGRAM_BUILD_LOG = 0x1183;

#define GPAP_CL_FUNCTIONS(X)                                                                   \
    X(cl_int, clGetPlatformIDs, (cl_uint, cl_platform_id *, cl_uint *))                        \
    X(cl_int, clGetDeviceIDs, (cl_platform_id, cl_bitfield, cl_uint, cl_device_id *, cl_uint *)) \
    X(cl_int, clGetDeviceInfo, (cl_device_id, cl_uint, size_t, void *, size_t *))              \
    X(cl_context, clCreateContext,                                                             \
      (const intptr_t *, cl_uint, const cl_device_id *,                                        \
       void (*)(const char *, const void *, size_t, void *), void *, cl_int *))                \
    X(cl_int, clReleaseContext, (cl_context))                                                  \
    X(cl_command_queue, clCreateCommandQueue, (cl_context, cl_device_id, cl_bitfield, cl_int *)) \
    X(cl_int, clReleaseCommandQueue, (cl_command_queue))                                       \
    X(cl_mem, clCreateBuffer, (cl_context, cl_bitfield, size_t, void *, cl_int *))             \
    X(cl_int, clReleaseMemObject, (cl_mem))                                                    \
    X(cl_int, clGetMemObjectInfo, (cl_mem, cl_uint, size_t, void *, size_t *))                 \
    X(cl_program, clCreateProgramWithSource,                                                   \
      (cl_context, cl_uint, const char **, const size_t *, cl_int *))                          \
    X(cl_int, clReleaseProgram, (cl_program))                                                  \
    X(cl_int, clBuildProgram,                                                                  \
      (cl_program, cl_uint, const cl_device_id *, const char *,                                \
       void (*)(cl_program, void *), void *))                                                  \
    X(cl_int, clGetProgramBuildInfo,                                                           \
      (cl_program, cl_device_id, cl_uint, size_t, void *, size_t *))                           \
    X(cl_kernel, clCreateKernel, (cl_program, const char *, cl_int *))                         \
    X(cl_int, clReleaseKernel, (cl_kernel))                                                    \
    X(cl_int, clSetKernelArg, (cl_kernel, cl_uint, size_t, const void *))                      \
    X(cl_int, clEnqueueNDRangeKernel,                                                          \
      (cl_command_queue, cl_kernel, cl_uint, const size_t *, const size_t *, const size_t *,   \
       cl_uint, const cl_event *, cl_event *))                                                 \
    X(cl_int, clEnqueueReadBuffer,                                                             \
      (cl_command_queue, cl_mem, cl_bool, size_t, size_t, void *, cl_uint, const cl_event *,   \
       cl_event *))                                                                            \
    X(cl_int, clEnqueueWriteBuffer,                                                            \
      (cl_command_queue, cl_mem, cl_bool, size_t, size_t, const void *, cl_uint,               \
       const cl_event *, cl_event *))                                                          \
    X(cl_int, clEnqueueCopyBuffer,                                                             \
      (cl_command_queue, cl_mem, cl_mem, size_t, size_t, size_t, cl_uint, const cl_event *,    \
       cl_event *))                                                                            \
    X(cl_int, clEnqueueFillBuffer,                                                             \
      (cl_command_queue, cl_mem, const void *, size_t, size_t, size_t, cl_uint,                \
       const cl_event *, cl_event *))                                                          \
    X(cl_int, clFinish, (cl_command_queue))

struct ClApi {
#define X(ret, name, args) ret (*name) args = nullptr;
    GPAP_CL_FUNCTIONS(X)
#undef X
};

const char *cl_error_name(cl_int rc) {
    switch (rc) {
    case -1: return "device not found";
    case -4: return "memory object allocation failure";
    case -5: return "out of resources";
    case -6: return "out of host memory";
    case -11: return "program build failure";
    case -30: return "invalid value";
    case -38: return "invalid memory object";
    case -46: return "invalid kernel name";
    case -51: return "invalid argument size";
    case -52: return "invalid kernel arguments";
    case -54: return "invalid work group size";
    case -61: return "invalid buffer size";
    case -1001: return "no OpenCL driver is registered (no ICD found)";
    default: return "see the OpenCL error codes";
    }
}

/* A failed call's status: memory the device could not back is GPAP_ERR_MEMORY, as on CUDA;
 * anything else is GPAP_ERR_CUDA, the status for "a GPU driver call failed". */
gpap_status cl_status(cl_int rc) {
    return rc == CL_MEM_OBJECT_ALLOCATION_FAILURE ? GPAP_ERR_MEMORY : GPAP_ERR_CUDA;
}

gpap_status cl_fail(const char *what, cl_int rc) {
    set_error("OpenCL: %s failed with %d (%s)", what, (int)rc, cl_error_name(rc));
    return cl_status(rc);
}

#define GPAP_CL(call)                                                                    \
    do {                                                                                 \
        cl_int _rc = (call);                                                             \
        if (_rc != CL_SUCCESS) return cl_fail(#call, _rc);                               \
    } while (0)

/* ------------------------------------------------------------------ the kernel list */

/* THE kernel list and launch rules: gpap/opencl_launch.hpp, shared with host plugs. */
using namespace opencl;
using ClSpec = opencl::Spec;

/* ------------------------------------------------------------------ devices and programs */

/* The clock a queued launch reads (bcp.cl, "the device clock"). */
enum class ClClock { NONE, PTX };

struct ClDevice {
    cl_device_id id = nullptr;
    std::string name;                    /* "<device> (<OpenCL version string>)" */
    int64_t total_mem = 0;
    int64_t max_alloc = 0;               /* its one-buffer limit, or GPAP_OPENCL_MAX_BUFFER's */
    int pieces = 1;                      /* buffers one row buffer may span: GPAP_PIECES */
    size_t max_group = 1;
    bool gpu = false;                    /* CL_DEVICE_TYPE_GPU: it may drive a display */
    std::string pieces_error;            /* why its pieces program did not compile, if not */
    /* The clock bcp.cl is compiled with (pick_clock; NONE after a refused build). */
    ClClock clock = ClClock::NONE;
    /* built on first use, then shared by every engine on this device: the program for row
     * buffers in one piece, and the one for `pieces` (when that is more than one) */
    cl_context ctx = nullptr;
    cl_program program = nullptr;
    cl_program program_pieces = nullptr;
    /* The same two for the int64 packed word, built on the first ask for a .p64 kernel
     * (ensure_word64): what the device has of them, and the build log of a refusal. */
    bool word64_tried = false;
    bool word64_atomics = true;          /* may use them: false under GPAP_OPENCL_INT64_ATOMICS=0 */
    Word64 word64 = NO_WORD64;
    std::string word64_error;
    cl_program program64 = nullptr;
    cl_program program64_pieces = nullptr;
};

/* OpenCL has no free-memory query: the report is the device total, and its one-buffer limit. */
gpap_status report(const ClDevice &d, GpuMemory *out) {
    *out = GpuMemory{};
    out->total = d.total_mem;
    out->free = d.total_mem;
    out->source = GpuMemory::TOTAL;
    out->max_buffer = d.max_alloc;
    out->max_pieces = d.pieces;
    return GPAP_OK;
}

/* $GPAP_OPENCL_MAX_BUFFER, in bytes: a lower one-buffer limit than the device's, FOR TESTS, so
 * a small formula runs its row buffers in pieces on any device (PoCL's CPU driver, Oclgrind).
 * Read once, when the plug first lists its devices. 0 = unset; -1 = malformed (an error). */
int64_t max_buffer_override() {
    const char *v = std::getenv("GPAP_OPENCL_MAX_BUFFER");
    if (!v || !*v) return 0;
    char *end = nullptr;
    errno = 0;
    const long long n = std::strtoll(v, &end, 10);
    return (errno || *end || n <= 0) ? -1 : (int64_t)n;
}

/* $GPAP_QUEUE_CLOCK=0 compiles bcp.cl without a clock on every device, FOR TESTS and as an
 * escape hatch for a vendor whose clock misbehaves; a queued launch then never stops early
 * there. The engine reads the same switch on every call (QueuedCall::begin); the plug reads it
 * once, when it first lists its devices. 0 = a clock where the device has one (unset, or 1);
 * 1 = none (0); -1 = malformed (an error). */
int clock_override() {
    const char *v = std::getenv("GPAP_QUEUE_CLOCK");
    if (!v || !*v || std::strcmp(v, "1") == 0) return 0;
    return std::strcmp(v, "0") == 0 ? 1 : -1;
}

/* $GPAP_OPENCL_INT64_ATOMICS=0 builds the int64 word's program without its 64-bit atomics on
 * every device, FOR TESTS: no device the suite runs on lacks cl_khr_int64_base_atomics, and this
 * is how the program such a device runs is built and run there (test_opencl_backend.py). Read
 * once, when the plug first lists its devices. 0 = the atomics where the device lists them
 * (unset, or 1); 1 = none (0); -1 = malformed (an error). */
int atomics_override() {
    const char *v = std::getenv("GPAP_OPENCL_INT64_ATOMICS");
    if (!v || !*v || std::strcmp(v, "1") == 0) return 0;
    return std::strcmp(v, "0") == 0 ? 1 : -1;
}

/* Buffers one row buffer may span on a device: as many as it takes to hold the whole device in
 * buffers of `max_alloc`, so the row state is never bounded by the limit before memory, within
 * what the kernels take: at most kMaxPieces, and kRowSlots row buffers' pieces among a kernel's
 * argument bytes beside the kOtherArgs pointers of the widest kernel's other arguments. */
int device_pieces(int64_t total, int64_t max_alloc, size_t max_param) {
    if (max_alloc <= 0 || total <= max_alloc) return 1;
    int64_t p = (total + max_alloc - 1) / max_alloc;
    const int64_t by_args = ((int64_t)max_param / 8 - kOtherArgs) / kRowSlots;
    p = std::min<int64_t>({p, kMaxPieces, std::max<int64_t>(by_args, 1)});
    return (int)std::max<int64_t>(p, 1);
}

std::mutex g_mu;                         /* guards everything below */
ClApi g_cl;
bool g_loaded = false;
/* GPUs first, then every other device. Never destroyed: an engine freed while the process
 * exits still points into it. */
std::vector<ClDevice> &g_devices = *new std::vector<ClDevice>();

std::string device_string(cl_device_id id, cl_uint what) {
    size_t n = 0;
    if (g_cl.clGetDeviceInfo(id, what, 0, nullptr, &n) != CL_SUCCESS || n == 0) return "";
    std::string s(n, '\0');
    if (g_cl.clGetDeviceInfo(id, what, n, &s[0], nullptr) != CL_SUCCESS) return "";
    while (!s.empty() && s.back() == '\0') s.pop_back();
    return s;
}

/* The clock a device's queued launches can read: NVIDIA's `%globaltimer`, which counts
 * nanoseconds, where the device lists NVIDIA's extension, else none. Inline PTX compiles on
 * NVIDIA's own driver; PoCL's CUDA driver lists the extension too but refuses the PTX, and
 * ensure_program then builds without a clock. A clock counts only where its rate is stated
 * (issue 100): OpenCL leaves cl_khr_kernel_clock's rate to the device, so a device with only
 * that one (PoCL's CPU driver) has none, and a launch never trusts a rate gpap would have had
 * to measure. A device without a clock keeps the clock's rule, short launches where time
 * matters. */
ClClock pick_clock(cl_device_id id) {
    const std::string ext = device_string(id, CL_DEVICE_EXTENSIONS);
    return ext.find("cl_nv_device_attribute_query") != std::string::npos ? ClClock::PTX
                                                                          : ClClock::NONE;
}

/* Open the OpenCL library and list its devices, once. Call with g_mu held. */
gpap_status load_devices() {
    if (g_loaded) return GPAP_OK;
#ifndef GPAP_HAVE_DLOPEN
    set_error("the opencl backend is not available on this platform");
    return GPAP_ERR_CUDA;
#else
    /* $GPAP_OPENCL_LIB names the library; otherwise the system's ICD loader. */
    const char *env = std::getenv("GPAP_OPENCL_LIB");
    void *lib = nullptr;
    if (env && *env) {
        lib = dlopen(env, RTLD_NOW | RTLD_LOCAL);
    } else {
        for (const char *name : {"libOpenCL.so.1", "libOpenCL.so"})
            if ((lib = dlopen(name, RTLD_NOW | RTLD_LOCAL)) != nullptr) break;
    }
    if (!lib) {
        set_error("the opencl backend needs an OpenCL library and found none (%s). Install the "
                  "OpenCL ICD loader and a driver, or point GPAP_OPENCL_LIB at libOpenCL.so "
                  "(docs/OPENCL.md)", env && *env ? env : "libOpenCL.so.1");
        return GPAP_ERR_CUDA;
    }
#define X(ret, name, args)                                                               \
    g_cl.name = reinterpret_cast<ret (*) args>(dlsym(lib, #name));                       \
    if (!g_cl.name) {                                                                    \
        set_error("the OpenCL library has no %s (OpenCL 1.2 is required)", #name);       \
        return GPAP_ERR_CUDA;                                                            \
    }
    GPAP_CL_FUNCTIONS(X)
#undef X

    cl_uint n_platforms = 0;
    cl_int rc = g_cl.clGetPlatformIDs(0, nullptr, &n_platforms);
    if (rc != CL_SUCCESS || n_platforms == 0) {
        set_error("OpenCL reports no platform (%d: %s). Is a driver (ICD) installed and "
                  "registered? `clinfo -l` lists what the loader sees (docs/OPENCL.md)",
                  (int)rc, cl_error_name(rc));
        return GPAP_ERR_CUDA;
    }
    std::vector<cl_platform_id> platforms(n_platforms);
    GPAP_CL(g_cl.clGetPlatformIDs(n_platforms, platforms.data(), nullptr));
    const int64_t cap = max_buffer_override();
    if (cap < 0) {
        set_error("GPAP_OPENCL_MAX_BUFFER must be a positive number of bytes, not '%s'",
                  std::getenv("GPAP_OPENCL_MAX_BUFFER"));
        return GPAP_ERR_ARG;
    }
    const int no_clock = clock_override();
    if (no_clock < 0) {
        set_error("GPAP_QUEUE_CLOCK must be 0 or 1, not '%s'", std::getenv("GPAP_QUEUE_CLOCK"));
        return GPAP_ERR_ARG;
    }
    const int no_atomics = atomics_override();
    if (no_atomics < 0) {
        set_error("GPAP_OPENCL_INT64_ATOMICS must be 0 or 1, not '%s'",
                  std::getenv("GPAP_OPENCL_INT64_ATOMICS"));
        return GPAP_ERR_ARG;
    }
    std::vector<ClDevice> gpus, others;
    for (cl_platform_id p : platforms) {
        cl_uint n = 0;
        if (g_cl.clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, 0, nullptr, &n) != CL_SUCCESS || n == 0)
            continue;                    /* a platform with no device is not an error */
        std::vector<cl_device_id> ids(n);
        if (g_cl.clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, n, ids.data(), nullptr) != CL_SUCCESS)
            continue;
        for (cl_device_id id : ids) {
            ClDevice d;
            d.id = id;
            d.name = device_string(id, CL_DEVICE_NAME) + " (" +
                     device_string(id, CL_DEVICE_VERSION) + ")";
            cl_ulong mem = 0, max_alloc = 0;
            size_t group = 1;
            cl_bitfield type = 0;
            const bool known =
                g_cl.clGetDeviceInfo(id, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(mem), &mem,
                                     nullptr) == CL_SUCCESS &&
                g_cl.clGetDeviceInfo(id, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(max_alloc),
                                     &max_alloc, nullptr) == CL_SUCCESS &&
                g_cl.clGetDeviceInfo(id, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(group), &group,
                                     nullptr) == CL_SUCCESS &&
                g_cl.clGetDeviceInfo(id, CL_DEVICE_TYPE, sizeof(type), &type, nullptr) ==
                    CL_SUCCESS;
            if (!known || mem == 0) continue;   /* the batch is sized from these: no guessing */
            d.total_mem = (int64_t)mem;
            d.max_alloc = (int64_t)max_alloc;
            if (cap > 0 && (d.max_alloc <= 0 || cap < d.max_alloc)) d.max_alloc = cap;
            size_t max_param = 1024;             /* OpenCL 1.2's least, if it cannot say */
            g_cl.clGetDeviceInfo(id, CL_DEVICE_MAX_PARAMETER_SIZE, sizeof(max_param), &max_param,
                                 nullptr);
            d.pieces = device_pieces(d.total_mem, d.max_alloc, max_param);
            d.max_group = std::max<size_t>(group, 1);
            d.gpu = (type & CL_DEVICE_TYPE_GPU) != 0;
            d.clock = no_clock ? ClClock::NONE : pick_clock(id);
            d.word64_atomics = !no_atomics;
            (d.gpu ? gpus : others).push_back(d);
        }
    }
    g_devices = gpus;
    g_devices.insert(g_devices.end(), others.begin(), others.end());
    if (g_devices.empty()) {
        set_error("OpenCL reports no device on any of its %u platform(s)", n_platforms);
        return GPAP_ERR_CUDA;
    }
    g_loaded = true;
    return GPAP_OK;
#endif
}

/* The device at `ordinal` (GPUs first). Call with g_mu held. */
gpap_status device_at(int ordinal, ClDevice **out) {
    GPAP_TRY(load_devices());
    if (ordinal < 0 || ordinal >= (int)g_devices.size()) {
        set_error("OpenCL device %d does not exist (%d device(s); 0 is %s)", ordinal,
                  (int)g_devices.size(), g_devices[0].name.c_str());
        return GPAP_ERR_ARG;
    }
    *out = &g_devices[(size_t)ordinal];
    return GPAP_OK;
}

/* bcp.cl compiled on the device's context for row buffers of up to `pieces` buffers, with the
 * device's clock: its int32-word program, or with `word64` the int64-word one, with or without
 * its WAVE kernels. */
gpap_status build_program(ClDevice *d, int pieces, cl_program *out, Word64 word64 = NO_WORD64) {
    cl_int rc = CL_SUCCESS;
    const char *src = gpap_cl_source;
    const size_t len = gpap_cl_source_len;
    cl_program prog = g_cl.clCreateProgramWithSource(d->ctx, 1, &src, &len, &rc);
    if (rc != CL_SUCCESS || !prog) return cl_fail("clCreateProgramWithSource", rc);
    const std::string options =
        "-D GPAP_PIECES=" + std::to_string(pieces) +
        (d->clock == ClClock::PTX ? " -D GPAP_CLOCK_PTX" : "") +
        (word64 >= WORD64 ? " -D GPAP_WORD64" : "") +
        (word64 == WORD64_ATOMICS ? " -D GPAP_WORD64_ATOMICS" : "");
    rc = g_cl.clBuildProgram(prog, 1, &d->id, options.c_str(), nullptr, nullptr);
    if (rc != CL_SUCCESS) {
        size_t n = 0;
        g_cl.clGetProgramBuildInfo(prog, d->id, CL_PROGRAM_BUILD_LOG, 0, nullptr, &n);
        std::string log(n, '\0');
        if (n) g_cl.clGetProgramBuildInfo(prog, d->id, CL_PROGRAM_BUILD_LOG, n, &log[0], nullptr);
        set_error("OpenCL: cpp/kernels/bcp.cl (%d pieces%s) failed to compile on %s (%d). Build "
                  "log:\n%.700s", pieces, word64 >= WORD64 ? ", the int64 packed word" : "",
                  d->name.c_str(), (int)rc, log.c_str());
        g_cl.clReleaseProgram(prog);
        return GPAP_ERR_KERNEL;
    }
    *out = prog;
    return GPAP_OK;
}

/* The device's context and its programs, built on first use. Call with g_mu held. Both are
 * built here, never during a launch, where a compile would count against a call's deadline. A
 * device whose pieces program fails to compile is a device of one piece from then on: no row
 * buffer is split there, so no launch needs that program. Its build log is kept for the message
 * that refuses a row buffer for it, not left as the last error of an open that succeeded. */
gpap_status ensure_program(ClDevice *d) {
    if (d->program) return GPAP_OK;
    cl_int rc = CL_SUCCESS;
    if (!d->ctx) {
        d->ctx = g_cl.clCreateContext(nullptr, 1, &d->id, nullptr, nullptr, &rc);
        if (rc != CL_SUCCESS || !d->ctx) {
            d->ctx = nullptr;
            return cl_fail("clCreateContext", rc);
        }
    }
    const std::string before = get_error();
    if (build_program(d, 1, &d->program) != GPAP_OK) {
        /* A compiler that refuses the device's clock compiles bcp.cl without one, and the
         * pieces program below follows: its queued launches then never stop early. That build
         * log is not left as the last error of an open that succeeded either. */
        if (d->clock == ClClock::NONE) return GPAP_ERR_KERNEL;
        d->clock = ClClock::NONE;
        GPAP_TRY(build_program(d, 1, &d->program));
        set_error("%s", before.c_str());
    }
    if (d->pieces > 1) {
        if (build_program(d, d->pieces, &d->program_pieces) != GPAP_OK) {
            d->pieces_error = get_error();
            d->pieces = 1;
            set_error("%s", before.c_str());
        }
    }
    return GPAP_OK;
}

/* The device's int64-word programs, built on the first ask (the plug's header says when). Call
 * with g_mu held, on a device ensure_program has opened. With the 64-bit atomics where the
 * device lists the extension, and without them where it does not, its compiler refuses them
 * or GPAP_OPENCL_INT64_ATOMICS=0 says so; a device that compiles neither has no int64 word,
 * and says why when asked for a kernel of it (bind). The last error is left as it was: this is
 * a question, not a call. */
void ensure_word64(ClDevice *d) {
    if (d->word64_tried) return;
    d->word64_tried = true;
    const std::string before = get_error();
    const bool listed = device_string(d->id, CL_DEVICE_EXTENSIONS)
                            .find("cl_khr_int64_base_atomics") != std::string::npos;
    Word64 have = listed && d->word64_atomics ? WORD64_ATOMICS : WORD64;
    if (build_program(d, 1, &d->program64, have) != GPAP_OK && have == WORD64_ATOMICS) {
        have = WORD64;
        build_program(d, 1, &d->program64, have);
    }
    if (!d->program64) {
        d->word64_error = get_error();
    } else {
        d->word64 = have;
        if (d->pieces > 1 && build_program(d, d->pieces, &d->program64_pieces, have) != GPAP_OK)
            d->word64_error = get_error();        /* said when a split row buffer needs it */
    }
    set_error("%s", before.c_str());
}

/* ------------------------------------------------------------------ one open device */

/* Whether a watchdog kills the device's long kernels: NVIDIA's query where it has one, else any
 * GPU counts as having one (gpu_api.hpp). */
bool timeout_of(const ClDevice *d);

class OpenClGpu final : public Gpu {
  public:
    OpenClGpu(ClDevice *d, cl_command_queue queue, cl_mem null_buf)
        : d_(d), queue_(queue), null_buf_(null_buf) {}

    ~OpenClGpu() override {
        for (auto &kv : split_)
            for (cl_mem p : kv.second->pieces) g_cl.clReleaseMemObject(p);
        for (auto &kernels : kernels_)
            for (auto &kv : kernels) {
                for (auto &p : kv.second.params) g_cl.clReleaseMemObject(p.buf);
                g_cl.clReleaseKernel(kv.second.kernel);
            }
        g_cl.clReleaseMemObject(null_buf_);
        g_cl.clReleaseCommandQueue(queue_);
    }

    const char *backend() const override { return "opencl"; }
    const char *device_name() const override { return d_->name.c_str(); }
    gpap_status make_current() override { return GPAP_OK; }     /* OpenCL has no current device */

    gpap_status memory(GpuMemory *out) override { return report(*d_, out); }

    gpap_status alloc(size_t bytes, GpuMem *out) override {
        /* The limit is checked here, not left to the runtime: some report a buffer past it as
         * an invalid size, which is no memory status, and GPAP_OPENCL_MAX_BUFFER lowers it
         * below what any runtime would refuse. */
        if (d_->max_alloc > 0 && bytes > (size_t)d_->max_alloc) {
            set_error("OpenCL: a buffer of %zu bytes is past the %lld bytes this device allows "
                      "in one buffer (a smaller batch, or a smaller formula, needs less)", bytes,
                      (long long)d_->max_alloc);
            return GPAP_ERR_MEMORY;
        }
        /* The first write below waits on the in-order queue: drain it first, so an earlier
         * launch's error is reported as itself, not as this buffer's. */
        GPAP_CL(g_cl.clFinish(queue_));
        cl_int rc = CL_SUCCESS;
        cl_mem m = g_cl.clCreateBuffer(d_->ctx, CL_MEM_READ_WRITE, bytes, nullptr, &rc);
        if (rc != CL_SUCCESS || !m) {
            set_error("OpenCL: clCreateBuffer(%zu bytes) failed with %d (%s); this device "
                      "allows %lld bytes in one buffer. Use a smaller batch",
                      bytes, (int)rc, cl_error_name(rc), (long long)d_->max_alloc);
            return GPAP_ERR_MEMORY;
        }
        /* A runtime may back a buffer only when a command first uses it (NVIDIA's does), so a
         * buffer past the card is created here and fails later, at a launch, leaving rows with
         * no memory behind them. Writing one byte now, and waiting, backs it here instead: an
         * allocation the device cannot back fails in alloc, as on CUDA, where the ledger gives
         * its bytes back and the engine keeps no rows (GitHub issue 79). A runtime may say so as
         * "out of resources" (NVIDIA's does) rather than an allocation failure: both are memory. */
        const unsigned char z = 0;
        rc = g_cl.clEnqueueWriteBuffer(queue_, m, CL_TRUE, 0, 1, &z, 0, nullptr, nullptr);
        if (rc != CL_SUCCESS) {
            g_cl.clReleaseMemObject(m);
            set_error("OpenCL: the device could not back a buffer of %zu bytes: its first write "
                      "failed with %d (%s). Use a smaller batch",
                      bytes, (int)rc, cl_error_name(rc));
            return rc == CL_OUT_OF_RESOURCES ? GPAP_ERR_MEMORY : cl_status(rc);
        }
        *out = (GpuMem)m;
        return GPAP_OK;
    }

    /* One buffer where it fits; else pieces of as many whole rows as one buffer holds, the
     * last holding the rest, behind a handle of their own. */
    gpap_status alloc_rows(size_t rows, size_t row_bytes, GpuMem *out) override {
        const size_t bytes = rows * row_bytes;
        if (d_->max_alloc <= 0 || bytes <= (size_t)d_->max_alloc || row_bytes == 0)
            return alloc(bytes, out);
        const size_t per = (size_t)d_->max_alloc / row_bytes;
        if (per == 0) {
            set_error("OpenCL: one row of %zu bytes is past the %lld bytes this device allows in "
                      "one buffer", row_bytes, (long long)d_->max_alloc);
            return GPAP_ERR_MEMORY;
        }
        const size_t n = (rows + per - 1) / per;
        if (n > (size_t)d_->pieces) {
            set_error("OpenCL: %zu rows of %zu bytes need %zu buffers of the %lld bytes this "
                      "device allows in one, and its kernels take %d. Use a smaller batch%s%.400s",
                      rows, row_bytes, n, (long long)d_->max_alloc, d_->pieces,
                      d_->pieces_error.empty() ? "" : ". They take one because ",
                      d_->pieces_error.c_str());
            return GPAP_ERR_MEMORY;
        }
        auto b = std::make_unique<RowBuf>();
        b->row_bytes = row_bytes;
        b->piece_rows = per;
        b->bytes = bytes;
        for (size_t i = 0; i < n; ++i) {
            GpuMem m = 0;
            const gpap_status st = alloc(std::min(per, rows - i * per) * row_bytes, &m);
            if (st != GPAP_OK) {
                for (cl_mem p : b->pieces) g_cl.clReleaseMemObject(p);
                return st;
            }
            b->pieces.push_back((cl_mem)m);
        }
        const GpuMem h = (GpuMem)b.get();
        split_[h] = std::move(b);
        *out = h;
        return GPAP_OK;
    }

    void free(GpuMem m) override {
        auto it = split_.find(m);
        if (it != split_.end()) {
            for (cl_mem p : it->second->pieces) g_cl.clReleaseMemObject(p);
            split_.erase(it);
        } else if (m) {
            g_cl.clReleaseMemObject((cl_mem)m);
        }
    }

    gpap_status zero(GpuMem m, size_t bytes) override {
        const unsigned char z = 0;
        if (!m || !bytes) return GPAP_OK;           /* no buffer: nothing to zero */
        Span x;
        GPAP_TRY(span(m, 0, bytes, &x));
        GPAP_CL(g_cl.clEnqueueFillBuffer(queue_, x.mem, &z, 1, x.offset, bytes, 0, nullptr,
                                         nullptr));
        return GPAP_OK;
    }

    gpap_status upload(GpuMem dst, const void *src, size_t bytes) override {
        if (!bytes) return GPAP_OK;
        Span x;
        GPAP_TRY(span(dst, 0, bytes, &x));
        GPAP_CL(g_cl.clEnqueueWriteBuffer(queue_, x.mem, CL_TRUE, x.offset, bytes, src, 0, nullptr,
                                          nullptr));
        return GPAP_OK;
    }

    gpap_status download(void *dst, GpuMem src, size_t offset, size_t bytes) override {
        if (!bytes) return GPAP_OK;
        Span x;
        GPAP_TRY(span(src, offset, bytes, &x));
        GPAP_CL(g_cl.clEnqueueReadBuffer(queue_, x.mem, CL_TRUE, x.offset, bytes, dst, 0, nullptr,
                                         nullptr));
        return GPAP_OK;
    }

    gpap_status copy(GpuMem dst, GpuMem src, size_t bytes) override {
        if (!bytes) return GPAP_OK;
        Span to, from;
        GPAP_TRY(span(dst, 0, bytes, &to));
        GPAP_TRY(span(src, 0, bytes, &from));
        GPAP_CL(g_cl.clEnqueueCopyBuffer(queue_, from.mem, to.mem, from.offset, to.offset, bytes, 0,
                                         nullptr, nullptr));
        return GPAP_OK;
    }

    gpap_status adopt(uintptr_t, GpuMem *) override {
        set_error("the opencl backend takes host arrays: a device pointer (the `_dev` entry "
                  "points) is a CUDA address and means nothing to OpenCL");
        return GPAP_ERR_ARG;
    }

    /* A WAVE kernel needs work groups of kWaveW items: a device that cannot form one does not
     * have it, and the engine then dispatches scalar. The clock stamp and the queued kernels
     * built to stop exist only where bcp.cl was compiled with a clock. A kernel of the int64
     * packed word exists where its program compiled, which the first ask finds out. */
    bool has_kernel(const char *key) const override {
        return kernel_available(key, d_->max_group, d_->clock != ClClock::NONE, word64_for(key));
    }

    bool kernel_timeout() const override { return timeout_of(d_); }

    /* `%globaltimer` counts nanoseconds by PTX's specification; the core checks that it does
     * on this device (device_clock_hz). */
    double stated_clock_hz() const override { return d_->clock == ClClock::PTX ? 1e9 : 0.0; }

    gpap_status run(const char *key, int64_t n0, int64_t n1,
                    std::initializer_list<GpuArg> args) override {
        if (n0 <= 0 || n1 <= 0) return GPAP_OK;             /* empty extent: nothing to do */
        /* Split row buffers take the program built for the device's pieces; otherwise every row
         * buffer is one buffer, and the one-piece program runs. Where nothing is split, as on
         * every formula below the limit, there is nothing to look for. */
        bool split = false;
        if (!split_.empty())
            if (const ClSpec *spec = find_spec(key)) {
                int pos = 0;
                for (const GpuArg &a : args) {
                    if (a.kind != GpuArg::BUF) continue;
                    if ((spec->rows & (1u << pos++)) && split_.count(a.mem)) split = true;
                }
            }
        const int n_pieces = split ? d_->pieces : 1;
        Bound *k = nullptr;
        GPAP_TRY(bind(key, split, &k));

        /* The parameter block, then the buffers in order (the layout at the top of bcp.cl):
         * a row buffer is its pieces, padded with the null buffer to the device's count, and
         * its rows per piece go in the block's next row slot. */
        const std::vector<int64_t> prm =
            param_block(*k->spec, n0, n1, args, [&](GpuMem m) {
                auto it = split_.find(m);
                return it == split_.end() ? kOnePiece : (int64_t)it->second->piece_rows;
            });
        cl_mem prm_buf = nullptr;
        GPAP_TRY(params(k, prm, &prm_buf));
        GPAP_CL(g_cl.clSetKernelArg(k->kernel, 0, sizeof(cl_mem), &prm_buf));
        std::vector<cl_mem> views;           /* copies standing in for offset arguments */
        cl_uint slot = 1;
        int pos = 0;
        gpap_status st = GPAP_OK;
        auto set_arg = [&](cl_mem m) {
            const cl_int rc = g_cl.clSetKernelArg(k->kernel, slot++, sizeof(cl_mem), &m);
            return rc == CL_SUCCESS ? GPAP_OK : cl_fail("clSetKernelArg", rc);
        };
        for (const GpuArg &a : args) {
            if (a.kind != GpuArg::BUF) continue;
            const bool row_arg = (k->spec->rows & (1u << pos++)) != 0;
            auto it = split_.find(a.mem);
            if (row_arg) {
                if (a.offset) {
                    set_error("OpenCL: kernel '%s' was given row buffer argument %d at an offset; "
                              "a row buffer is passed whole", key, pos - 1);
                    st = GPAP_ERR_ARG;
                    break;
                }
                if (it == split_.end()) {           /* one buffer: piece 0, the rest unused */
                    st = set_arg(a.mem ? (cl_mem)a.mem : null_buf_);
                    for (int p = 1; p < n_pieces && st == GPAP_OK; ++p) st = set_arg(null_buf_);
                } else {
                    const std::vector<cl_mem> &pieces = it->second->pieces;
                    for (int p = 0; p < n_pieces && st == GPAP_OK; ++p)
                        st = set_arg(p < (int)pieces.size() ? pieces[(size_t)p] : null_buf_);
                }
                if (st != GPAP_OK) break;
                continue;
            }
            if (it != split_.end()) {
                set_error("OpenCL: kernel '%s' takes argument %d as one buffer, and it is a row "
                          "buffer in %zu pieces", key, pos - 1, it->second->pieces.size());
                st = GPAP_ERR_ARG;
                break;
            }
            cl_mem m = a.mem ? (cl_mem)a.mem : null_buf_;
            if (a.offset) {
                st = view(m, a.offset, &m);
                if (st != GPAP_OK) break;
                views.push_back(m);
            }
            st = set_arg(m);
            if (st != GPAP_OK) break;
        }
        if (st == GPAP_OK) {
            const Launch l = launch(*k->spec, n0, n1, d_->max_group);
            size_t global = l.global, local = l.local;
            const cl_int rc = g_cl.clEnqueueNDRangeKernel(queue_, k->kernel, 1, nullptr, &global,
                                                          &local, 0, nullptr, nullptr);
            if (rc != CL_SUCCESS) {
                set_error("OpenCL: launching kernel '%s' failed with %d (%s)", key, (int)rc,
                          cl_error_name(rc));
                st = cl_status(rc);
            }
        }
        /* The queued launch keeps its own reference to every buffer it was given. */
        for (cl_mem m : views) g_cl.clReleaseMemObject(m);
        return st;
    }

  private:
    /* A row buffer past the limit: its pieces, each `piece_rows` rows of `row_bytes` but the
     * last, which holds the rest of `bytes`. */
    struct RowBuf {
        size_t row_bytes = 0, piece_rows = 0, bytes = 0;
        std::vector<cl_mem> pieces;
    };
    /* Where a byte range of a buffer lies: the buffer and the range's offset in it. */
    struct Span {
        cl_mem mem;
        size_t offset;
    };

    /* Where the bytes [offset, offset + bytes) of `m` lie: in `m` itself for a plain buffer, in
     * the piece that holds them for a split one. A piece holds whole rows, and the engine moves
     * a row buffer's bytes a row at a time (a row read back, row 0 copied out), so a range
     * across two pieces is refused rather than stitched from both: no call needs that, and a
     * path no test runs is a path no test checks. */
    gpap_status span(GpuMem m, size_t offset, size_t bytes, Span *out) const {
        auto it = split_.find(m);
        if (it == split_.end()) {
            *out = {(cl_mem)m, offset};
            return GPAP_OK;
        }
        const RowBuf &b = *it->second;
        const size_t piece = b.piece_rows * b.row_bytes;
        const size_t i = offset / piece, at = offset % piece;
        if (offset + bytes > b.bytes || at + bytes > piece) {
            set_error("OpenCL: bytes %zu to %zu of a %zu-byte row buffer in pieces of %zu bytes "
                      "are not in one piece; the plug moves a row buffer's bytes one piece at a "
                      "time", offset, offset + bytes, b.bytes, piece);
            return GPAP_ERR_ARG;
        }
        *out = {b.pieces[i], at};
        return GPAP_OK;
    }

    struct Params {
        std::vector<int64_t> values;
        cl_mem buf;
    };
    struct Bound {
        const ClSpec *spec = nullptr;
        cl_kernel kernel = nullptr;
        std::vector<Params> params;         /* the few parameter blocks this kernel runs with */
    };

    gpap_status bind(const char *key, bool split, Bound **out) {
        auto &kernels = kernels_[split ? 1 : 0];
        auto it = kernels.find(key);
        if (it != kernels.end()) {
            *out = &it->second;
            return GPAP_OK;
        }
        const ClSpec *spec = find_spec(key);
        if (!spec) {
            set_error("kernel '%s' is not part of the opencl backend, which ships the fixpoint "
                      "kernels and the support kernels (no sampling trajectory). Use "
                      "GPAP_BACKEND=cuda for it", key);
            return GPAP_ERR_KERNEL;
        }
        if (spec->clocked && d_->clock == ClClock::NONE) {
            set_error("kernel '%s' reads the device clock, and %s has none bcp.cl can read", key,
                      d_->name.c_str());
            return GPAP_ERR_KERNEL;
        }
        const Word64 word64 = word64_for(key);
        if (spec->word != W32 && word64 == NO_WORD64) {
            set_error("kernel '%s' is of the int64 packed word, which bcp.cl does not compile "
                      "for on %s: %.600s", key, d_->name.c_str(), d_->word64_error.c_str());
            return GPAP_ERR_KERNEL;
        }
        if (spec->word == W64_ATOMIC && word64 < WORD64_ATOMICS) {
            set_error("kernel '%s' updates an int64 packed word with a 64-bit atomic "
                      "(cl_khr_int64_base_atomics), which %s does not have. Use the scalar "
                      "kernel (GPAP_KERNEL=scalar) on this device", key, d_->name.c_str());
            return GPAP_ERR_KERNEL;
        }
        if (!has_kernel(key)) {
            set_error("kernel '%s' needs work groups of %d items and %s allows %zu. Use the "
                      "scalar kernel (GPAP_KERNEL=scalar) on this device", key, spec->chunk,
                      d_->name.c_str(), d_->max_group);
            return GPAP_ERR_KERNEL;
        }
        const std::string fn = function_name(key);
        /* A split buffer exists only where the device takes pieces, whose program was built
         * with the first (ensure_program). */
        cl_program program = spec->word != W32 ? (split ? d_->program64_pieces : d_->program64)
                                               : (split ? d_->program_pieces : d_->program);
        if (!program) {
            set_error("OpenCL: kernel '%s' was given a row buffer in pieces, and this device has "
                      "no program for them%s%.600s", key, spec->word != W32 ? ": " : "",
                      spec->word != W32 ? d_->word64_error.c_str() : "");
            return GPAP_ERR_KERNEL;
        }
        cl_int rc = CL_SUCCESS;
        cl_kernel kernel = g_cl.clCreateKernel(program, fn.c_str(), &rc);
        if (rc != CL_SUCCESS || !kernel) {
            set_error("OpenCL: kernel '%s' (function %s) is missing from bcp.cl: %d (%s)", key,
                      fn.c_str(), (int)rc, cl_error_name(rc));
            return GPAP_ERR_KERNEL;
        }
        Bound &b = kernels[key];
        b.spec = spec;
        b.kernel = kernel;
        *out = &b;
        return GPAP_OK;
    }

    /* A device buffer holding `values`. A sweep launches the same kernel with the same few
     * parameter blocks over and over, so they are kept; each is written once, at creation, and
     * never again — a queued launch may still be reading it. */
    gpap_status params(Bound *k, const std::vector<int64_t> &values, cl_mem *out) {
        for (const Params &p : k->params)
            if (p.values == values) {
                *out = p.buf;
                return GPAP_OK;
            }
        cl_int rc = CL_SUCCESS;
        cl_mem m = g_cl.clCreateBuffer(d_->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                       values.size() * sizeof(int64_t),
                                       const_cast<int64_t *>(values.data()), &rc);
        if (rc != CL_SUCCESS || !m) return cl_fail("clCreateBuffer(parameter block)", rc);
        if (k->params.size() >= 8) {         /* the oldest; a queued launch keeps its reference */
            g_cl.clReleaseMemObject(k->params.front().buf);
            k->params.erase(k->params.begin());
        }
        k->params.push_back({values, m});
        *out = m;
        return GPAP_OK;
    }

    /* A buffer holding `src` from `offset` on: what a kernel sees for an offset argument. A
     * copy, not a sub-buffer, whose offset would have to meet a device-specific alignment. */
    gpap_status view(cl_mem src, size_t offset, cl_mem *out) {
        size_t size = 0;
        GPAP_CL(g_cl.clGetMemObjectInfo(src, CL_MEM_SIZE, sizeof(size), &size, nullptr));
        if (offset >= size) {
            set_error("OpenCL: an argument offset of %zu is past its %zu-byte buffer", offset,
                      size);
            return GPAP_ERR_ARG;
        }
        cl_int rc = CL_SUCCESS;
        cl_mem m = g_cl.clCreateBuffer(d_->ctx, CL_MEM_READ_WRITE, size - offset, nullptr, &rc);
        if (rc != CL_SUCCESS || !m) return cl_fail("clCreateBuffer(argument view)", rc);
        rc = g_cl.clEnqueueCopyBuffer(queue_, src, m, offset, 0, size - offset, 0, nullptr,
                                      nullptr);
        if (rc != CL_SUCCESS) {
            g_cl.clReleaseMemObject(m);
            return cl_fail("clEnqueueCopyBuffer(argument view)", rc);
        }
        *out = m;
        return GPAP_OK;
    }

    /* What the device has of the int64-word program, for a key that needs it: asked once a
     * device, and compiled then. Where the program did not compile, its build log is left as
     * the last error, for the caller that reports the missing kernel (engine_init). */
    Word64 word64_for(const char *key) const {
        const ClSpec *spec = find_spec(key);
        if (!spec || spec->word == W32) return NO_WORD64;
        std::lock_guard<std::mutex> lock(g_mu);
        ensure_word64(d_);
        if (d_->word64 == NO_WORD64) set_error("%s", d_->word64_error.c_str());
        return d_->word64;
    }

    ClDevice *d_;                           /* in g_devices, which outlives every engine */
    cl_command_queue queue_;                /* in order: a launch sees every earlier one */
    cl_mem null_buf_;                       /* what a kernel gets for a "no buffer" argument */
    std::unordered_map<std::string, Bound> kernels_[2];   /* bound from each program: 1 = pieces */
    /* The row buffers past the limit, by the handle alloc_rows gave out: never a cl_mem, so a
     * call that forgot to resolve one fails instead of reaching its first piece alone. */
    std::unordered_map<GpuMem, std::unique_ptr<RowBuf>> split_;
};

gpap_status opencl_open(int device, Gpu **out) {
    std::lock_guard<std::mutex> lock(g_mu);
    ClDevice *d = nullptr;
    GPAP_TRY(device_at(device, &d));
    GPAP_TRY(ensure_program(d));
    cl_int rc = CL_SUCCESS;
    cl_command_queue queue = g_cl.clCreateCommandQueue(d->ctx, d->id, 0, &rc);
    if (rc != CL_SUCCESS || !queue) return cl_fail("clCreateCommandQueue", rc);
    cl_mem null_buf = g_cl.clCreateBuffer(d->ctx, CL_MEM_READ_WRITE, 16, nullptr, &rc);
    if (rc != CL_SUCCESS || !null_buf) {
        g_cl.clReleaseCommandQueue(queue);
        return cl_fail("clCreateBuffer", rc);
    }
    *out = new OpenClGpu(d, queue, null_buf);
    return GPAP_OK;
}

gpap_status opencl_memory(int device, GpuMemory *out) {
    std::lock_guard<std::mutex> lock(g_mu);
    ClDevice *d = nullptr;
    GPAP_TRY(device_at(device, &d));
    return report(*d, out);
}

/* OpenCL cannot say how many warps a device keeps resident. The WAVE dispatch reads this for
 * formulas below its clause threshold only, so those always run scalar here. */
int32_t opencl_resident_warps(int) { return 0; }

/* Only NVIDIA's extension says whether a watchdog kills a device's long kernels. Any other GPU
 * may drive a display whose watchdog or hang check kills a long kernel, so a GPU that cannot be
 * asked is taken to have one, and keeps short launches; a device that is not a GPU has none.
 * One the plug cannot look up counts as a GPU (gpu_api.hpp). */
bool opencl_kernel_timeout(int device) {
    std::lock_guard<std::mutex> lock(g_mu);
    ClDevice *d = nullptr;
    if (device_at(device, &d) != GPAP_OK) return true;
    return timeout_of(d);
}

bool timeout_of(const ClDevice *d) {
    if (device_string(d->id, CL_DEVICE_EXTENSIONS).find("cl_nv_device_attribute_query") ==
        std::string::npos)
        return d->gpu;
    cl_bool on = 0;
    if (g_cl.clGetDeviceInfo(d->id, CL_DEVICE_KERNEL_EXEC_TIMEOUT_NV, sizeof(on), &on,
                             nullptr) != CL_SUCCESS)
        return d->gpu;
    return on != 0;
}

/* 0 where the library or a device is missing, with the error set (load_devices). */
int32_t opencl_count() {
    std::lock_guard<std::mutex> lock(g_mu);
    if (load_devices() != GPAP_OK) return 0;
    return (int32_t)g_devices.size();
}

gpap_status opencl_describe(int device, gpap_device_info *out) {
    std::lock_guard<std::mutex> lock(g_mu);
    ClDevice *d = nullptr;
    GPAP_TRY(device_at(device, &d));
    *out = gpap_device_info{};
    std::snprintf(out->name, sizeof(out->name), "%s", d->name.c_str());
    out->total_bytes = d->total_mem;
    cl_uint units = 0;
    if (g_cl.clGetDeviceInfo(d->id, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(units), &units,
                             nullptr) == CL_SUCCESS)
        out->compute_units = (int32_t)units;
    return GPAP_OK;
}

}  // namespace

const GpuDriver kOpenClDriver = {"opencl", opencl_open, opencl_memory, opencl_resident_warps,
                                 opencl_kernel_timeout, opencl_count, opencl_describe};

}  // namespace gpap
