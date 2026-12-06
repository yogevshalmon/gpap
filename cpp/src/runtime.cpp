/* Error strings, the backend choice, device buffers, version and build id. */
#include "gpap_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#if defined(__linux__) || defined(__APPLE__)
#include <dlfcn.h>                 /* dladdr, for gpap_build_id */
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

/* $GPAP_BACKEND picks the plug. Read on every call, never cached: a process may open engines on
 * both, which is how the two are compared on one device. */
const GpuDriver *gpu_driver() {
    const char *b = std::getenv("GPAP_BACKEND");
    if (!b || !*b || std::strcmp(b, "cuda") == 0) return &kCudaDriver;
    if (std::strcmp(b, "opencl") == 0) return &kOpenClDriver;
    set_error("GPAP_BACKEND='%s' is not a backend: use cuda (the default) or opencl", b);
    return nullptr;
}

double measure_clock_hz(Gpu *g, double nominal_hz) {
    const std::string before = get_error();
    GpuMem stamp_buf = 0;
    if (!g->has_kernel("clock") || g->alloc(16, &stamp_buf) != GPAP_OK) {
        set_error("%s", before.c_str());
        return 0.0;
    }
    auto host_seconds = [] {
        return std::chrono::duration<double>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    };
    auto stamp = [&](int64_t *ticks, double *at) {
        const double sent = host_seconds();
        if (g->run("clock", 1, 1, {buf(stamp_buf)}) != GPAP_OK ||
            g->download(ticks, stamp_buf, 8, sizeof(*ticks)) != GPAP_OK)
            return false;
        *at = 0.5 * (sent + host_seconds());
        return true;
    };
    /* The first stamp warms the kernel (its first launch may load or compile it). Then up to
     * three windows of two stamps: a busy host can stall a launch before the device reads its
     * clock, which moves that stamp's time by half the stall, so one window can be wrong. A
     * clock whose rate is only checked passes with the first window that agrees with it; a
     * measured rate is the median of three. Every process that opens the device pays the gap
     * once, so a clock whose rate is only checked takes a short one: a stamp's latency varies
     * by microseconds on a quiet host, far under a tenth of it. A measured rate takes a longer
     * one, since its error carries into every deadline. */
    const auto gap = std::chrono::milliseconds(nominal_hz > 0.0 ? 5 : 50);
    int64_t c0 = 0, c1 = 0;
    double t0 = 0.0, t1 = 0.0;
    double rates[3];
    int n = 0;
    double agreed = 0.0;
    bool ok = stamp(&c0, &t0);
    while (ok && n < 3 && agreed == 0.0) {
        ok = stamp(&c0, &t0);
        if (!ok) break;
        std::this_thread::sleep_for(gap);
        ok = stamp(&c1, &t1) && t1 > t0;
        if (!ok) break;
        const double hz = (double)(c1 - c0) / (t1 - t0);
        if (nominal_hz > 0.0 && std::fabs(hz / nominal_hz - 1.0) <= 0.1) agreed = nominal_hz;
        rates[n++] = hz;
    }
    g->free(stamp_buf);
    set_error("%s", before.c_str());
    if (nominal_hz > 0.0) return agreed;
    if (!ok || n < 3) return 0.0;
    std::sort(rates, rates + 3);
    return rates[1] > 1e6 && rates[1] < 1e11 ? rates[1] : 0.0;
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
