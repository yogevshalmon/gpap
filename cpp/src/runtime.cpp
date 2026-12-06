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
    /* A plug's own buffer, not a DevBuf: no engine, and so no ledger, holds the device yet, and
     * it is freed before the open returns. */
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
    double hz = 0.0;
    if (nominal_hz > 0.0) {
        /* A clock that counts at a known rate is checked, not measured. Between two stamps'
         * reads lies at least b.sent - a.back and at most b.back - a.sent, however long either
         * launch waited for the device (a busy host, another process on the GPU), so a correct
         * clock is never rejected for a slow launch. A window is conclusive when those bounds
         * are within a tenth of each other; a wider one is tried again with twice the gap.
         * Every process that opens the device pays the first gap, which is short: on a quiet
         * host a stamp takes microseconds. */
        double gap_s = 0.005;
        for (int w = 0; ok && w < 6; ++w, gap_s *= 2.0) {
            ok = stamp(&a);
            if (!ok) break;
            std::this_thread::sleep_for(std::chrono::duration<double>(gap_s));
            ok = stamp(&b);
            if (!ok) break;
            const double lo = b.sent - a.back, hi = b.back - a.sent;
            if (!(lo > 0.0) || hi - lo > 0.1 * lo) continue;
            const double counted = (double)(b.ticks - a.ticks) / nominal_hz;
            hz = counted >= 0.99 * lo && counted <= 1.01 * hi ? nominal_hz : 0.0;
            break;
        }
    } else {
        /* A measured rate is the median of three windows, each timed at the midpoints of its
         * stamps: a stalled launch moves one stamp's time by half the stall, so one window can
         * be wrong. Its gap is longer, since its error carries into every deadline. */
        double rates[3];
        int n = 0;
        while (ok && n < 3) {
            ok = stamp(&a);
            if (!ok) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            const double t0 = 0.5 * (a.sent + a.back);
            ok = stamp(&b);
            const double t1 = 0.5 * (b.sent + b.back);
            ok = ok && t1 > t0;
            if (!ok) break;
            rates[n++] = (double)(b.ticks - a.ticks) / (t1 - t0);
        }
        if (ok && n == 3) {
            std::sort(rates, rates + 3);
            if (rates[1] > 1e6 && rates[1] < 1e11) hz = rates[1];
        }
    }
    g->free(stamp_buf);
    set_error("%s", before.c_str());
    return hz;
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
