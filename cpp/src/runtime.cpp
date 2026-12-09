/* Error strings, the backend choice, device buffers, version and build id. */
#include "gpap_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#if defined(__linux__) || defined(__APPLE__)
#include <dlfcn.h>                 /* dladdr, for gpap_build_id */
#endif

/* CMake sets it (option GPAP_WITH_CUDA); a build without it is the default, CUDA build. */
#ifndef GPAP_WITH_CUDA
#define GPAP_WITH_CUDA 1
#endif

namespace gpap {

static thread_local char g_error[1024] = "";

void set_error(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_error, sizeof(g_error), fmt, ap);
    va_end(ap);
}

const char *get_error() { return g_error; }

const PackedSplit kPackedSplits[2] = {{16, 65535, 65535}, {8, 0xFFFFFF, 255}};

/* The plug named `b` (NULL or "" = the default); `source` says where the name came from, for
 * the message. A library built without CUDA (GPAP_WITH_CUDA=OFF) has the OpenCL plug only, and
 * it is the default there. */
static const GpuDriver *driver_named(const char *b, const char *source) {
#if GPAP_WITH_CUDA
    if (!b || !*b || std::strcmp(b, "cuda") == 0) return &kCudaDriver;
    if (std::strcmp(b, "opencl") == 0) return &kOpenClDriver;
    set_error("%s='%s' is not a backend: use cuda (the default) or opencl", source, b);
#else
    if (!b || !*b || std::strcmp(b, "opencl") == 0) return &kOpenClDriver;
    if (std::strcmp(b, "cuda") == 0)
        set_error("%s='cuda': this libgpap was built without CUDA (GPAP_WITH_CUDA=OFF); "
                  "use opencl", source);
    else
        set_error("%s='%s' is not a backend: this libgpap has opencl only", source, b);
#endif
    return nullptr;
}

/* $GPAP_BACKEND picks the plug. Read on every call, never cached: a process may open engines on
 * both, which is how the two are compared on one device. */
const GpuDriver *gpu_driver() { return driver_named(std::getenv("GPAP_BACKEND"), "GPAP_BACKEND"); }

gpap_status open_gpu(const char *backend, int device, std::unique_ptr<Gpu> *out) {
    if (!out) return GPAP_ERR_ARG;
    out->reset();
    const GpuDriver *driver =
        (backend && *backend) ? driver_named(backend, "open_gpu: backend") : gpu_driver();
    if (!driver) return GPAP_ERR_ARG;
    Gpu *g = nullptr;
    GPAP_TRY(driver->open(device, &g));
    out->reset(g);
    return GPAP_OK;
}

double check_clock_hz(Gpu *g) {
    const double hz = g->stated_clock_hz();
    if (!(hz > 0.0) || !g->has_kernel("clock")) return 0.0;
    const std::string before = get_error();
    /* A plug's own buffer, not a DevBuf: no engine, and so no ledger, holds the device yet
     * (device_clock_hz), and it is freed before the check returns. */
    GpuMem stamp_buf = 0;
    if (g->alloc(16, &stamp_buf) != GPAP_OK) {
        set_error("%s", before.c_str());
        return 0.0;
    }
    auto host_seconds = [] {
        return std::chrono::duration<double>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    };
    /* A stamp's device read falls between its launch (`sent`) and its download (`back`). */
    struct Stamp {
        int64_t ticks = 0;
        double sent = 0.0, back = 0.0;
    };
    auto stamp = [&](Stamp *s) {
        s->sent = host_seconds();
        if (g->run("clock", 1, 1, {buf(stamp_buf)}) != GPAP_OK ||
            g->download(&s->ticks, stamp_buf, 8, sizeof(s->ticks)) != GPAP_OK)
            return false;
        s->back = host_seconds();
        return true;
    };
    Stamp a, b;
    bool ok = stamp(&a);          /* warms the kernel: its first launch may load or compile it */
    double got = 0.0;
    /* The clock is checked, not measured. Between two stamps' reads lies at least b.sent -
     * a.back and at most b.back - a.sent, however long either launch waited for the device (a
     * busy host, another process on the GPU), so a correct clock is never rejected for a slow
     * launch. A window is conclusive when those bounds are within a tenth of each other; a
     * wider one is tried again with twice the gap. The first engine on the device pays the
     * first gap, which is short: on a quiet host a stamp takes microseconds. */
    double gap_s = 0.005;
    for (int w = 0; ok && w < 6; ++w, gap_s *= 2.0) {
        ok = stamp(&a);
        if (!ok) break;
        std::this_thread::sleep_for(std::chrono::duration<double>(gap_s));
        ok = stamp(&b);
        if (!ok) break;
        const double lo = b.sent - a.back, hi = b.back - a.sent;
        if (!(lo > 0.0) || hi - lo > 0.1 * lo) continue;
        const double counted = (double)(b.ticks - a.ticks) / hz;
        got = counted >= 0.99 * lo && counted <= 1.01 * hi ? hz : 0.0;
        break;
    }
    g->free(stamp_buf);
    set_error("%s", before.c_str());
    return got;
}

double device_clock_hz(const GpuDriver *driver, int device, Gpu *g) {
    /* Never destroyed, so an engine created while the process exits still finds them. */
    static std::mutex &mu = *new std::mutex();
    static auto &checked = *new std::map<std::pair<const GpuDriver *, int>, double>();
    std::lock_guard<std::mutex> lock(mu);
    const auto key = std::make_pair(driver, device);
    auto it = checked.find(key);
    if (it == checked.end()) it = checked.emplace(key, check_clock_hz(g)).first;
    return it->second;
}

/* The one allocation path of reserve and reserve_rows. Counted before the plug is asked, so a
 * refusal costs no allocation, and uncounted if the plug then fails: the ledger is never ahead
 * of the device for longer than one call. */
static gpap_status take(DevBuf &b, MemHolder &h, size_t n, size_t rows, size_t row_bytes) {
    b.release();
    GPAP_TRY(mem_take(h, b.kind, (int64_t)n));
    const gpap_status st =
        row_bytes ? h.gpu->alloc_rows(rows, row_bytes, &b.ptr) : h.gpu->alloc(n, &b.ptr);
    if (st != GPAP_OK) {
        mem_give(h, b.kind, (int64_t)n);
        b.ptr = 0;
        return st;
    }
    mem_got(h);
    b.owner = &h;
    b.bytes = n;
    b.row_bytes = row_bytes;
    return GPAP_OK;
}

gpap_status DevBuf::reserve(MemHolder &h, size_t n) {
    if (n == 0 || (n <= bytes && row_bytes == 0)) return GPAP_OK;
    return take(*this, h, n, 0, 0);
}

gpap_status DevBuf::reserve_rows(MemHolder &h, size_t rows, size_t width) {
    const size_t n = rows * width;
    if (n == 0) return GPAP_OK;           /* no row to hold: a formula with no long clause */
    if (n <= bytes && row_bytes == width) return GPAP_OK;
    return take(*this, h, n, rows, width);
}

gpap_status DevBuf::zero() {
    if (ptr && bytes) return owner->gpu->zero(ptr, bytes);
    return GPAP_OK;
}

void DevBuf::release() {
    if (ptr) {
        owner->gpu->free(ptr);
        mem_give(*owner, kind, (int64_t)bytes);
    }
    ptr = 0;
    bytes = 0;
    row_bytes = 0;
}

}  // namespace gpap

extern "C" const char *gpap_last_error(void) { return gpap::get_error(); }

#ifndef GPAP_VERSION_STR
#define GPAP_VERSION_STR "0.0.0-dev"      /* built outside CMake */
#endif
extern "C" const char *gpap_version(void) { return GPAP_VERSION_STR; }

/* Fingerprint of the loaded library's own file: FNV-1a 64 (the question is "same build?"). */
extern "C" const char *gpap_build_id(void) {
    /* Built once into a function-local static: the magic-static rule makes initialization
     * thread-safe and publishes the value only when COMPLETE — a hand-rolled memo would hand a
     * concurrent caller the bare "<version>+" prefix, identical for every build. */
    static const std::string id = [] {
        std::string digest = "unknown";
#if defined(__linux__) || defined(__APPLE__)
        Dl_info info{};
        /* Any symbol IN this library resolves to its file; gpap_version is as good as any. */
        if (dladdr(reinterpret_cast<const void *>(&gpap_version), &info) && info.dli_fname) {
            if (FILE *fp = std::fopen(info.dli_fname, "rb")) {
                uint64_t h = 1469598103934665603ull;    /* FNV-1a 64 offset basis */
                std::vector<unsigned char> buf(1 << 16);  /* heap: 64 KB overflows a small stack */
                size_t n;
                while ((n = std::fread(buf.data(), 1, buf.size(), fp)) > 0)
                    for (size_t i = 0; i < n; ++i) h = (h ^ buf[i]) * 1099511628211ull;
                /* ferror: a short read ends the loop as EOF does, so a truncated read would
                 * hash a PREFIX and return it as a fingerprint. */
                const bool complete = std::ferror(fp) == 0;
                std::fclose(fp);
                if (complete) {
                    char hex[17];
                    std::snprintf(hex, sizeof(hex), "%016llx", (unsigned long long)h);
                    digest = hex;
                }
            }
        }
#endif
        return std::string(GPAP_VERSION_STR) + "+" + digest;
    }();
    return id.c_str();
}
