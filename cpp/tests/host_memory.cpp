/* A driver for tests/engine/test_host_plug.py: the batch an engine on a host's own plug
 * (gpap::engine_create_on) sizes from what the plug says of its memory, with no device. The plug
 * holds its buffers in host memory, runs no kernel and reports the memory it is given, so the
 * engine's own sizing (gpap_check_chunk_size) runs as it would on a device.
 *
 * In:  one plug a line: source free total (source: GpuMemory::Source as a number; bytes)
 * Out: one line each: rows bound row_bytes message. rows is the batch, 0 where no row fits;
 *      bound is gpap_engine_batch_bound; row_bytes is one row's state (gpap_row_bytes); message
 *      is gpap_last_error() where no row fits, else "-".
 *
 * With the argument `lowered` it reads nothing: the plug counts what it holds against a grant,
 * refuses what passes it and reports what is left, never below 0. Vivify calls of 1,000 clauses, 10
 * and 1,000 run on it, the grant drops to a quarter of what is held, and calls of 10 and 600
 * follow.
 * Out: one line a call: clauses status held grant message. */
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <vector>

#include "gpap/gpap.h"
#include "gpap/gpu_api.hpp"

namespace {

/* A host's count of the memory it grants. */
struct Grant {
    int64_t bytes = 0, held = 0;
};

/* A device of host memory: every buffer is zeroed host memory, every kernel a no-op. With a
 * `grant` it holds to that instead of reporting `m`'s free memory. */
class HostMemory final : public gpap::Gpu {
  public:
    explicit HostMemory(const gpap::GpuMemory &m, Grant *grant = nullptr) : m_(m), grant_(grant) {}

    const char *backend() const override { return "host-memory"; }
    const char *device_name() const override { return "host memory"; }
    gpap_status make_current() override { return GPAP_OK; }
    gpap_status memory(gpap::GpuMemory *out) override {
        *out = m_;
        if (grant_) out->free = grant_->bytes > grant_->held ? grant_->bytes - grant_->held : 0;
        return GPAP_OK;
    }

    gpap_status alloc(size_t bytes, gpap::GpuMem *out) override {
        if (grant_ && grant_->held + (int64_t)bytes > grant_->bytes) {
            gpap::set_error("host-memory: %zu bytes pass the grant", bytes);
            return GPAP_ERR_MEMORY;
        }
        void *p = std::calloc(1, bytes ? bytes : 1);
        if (!p) {
            gpap::set_error("host-memory: no %zu bytes", bytes);
            return GPAP_ERR_MEMORY;
        }
        *out = (gpap::GpuMem)p;
        size_[*out] = (int64_t)bytes;
        if (grant_) grant_->held += (int64_t)bytes;
        return GPAP_OK;
    }
    void free(gpap::GpuMem m) override {
        if (grant_) grant_->held -= size_[m];
        size_.erase(m);
        std::free((void *)m);
    }
    gpap_status zero(gpap::GpuMem m, size_t bytes) override {
        std::memset((void *)m, 0, bytes);
        return GPAP_OK;
    }
    gpap_status upload(gpap::GpuMem dst, const void *src, size_t bytes) override {
        std::memcpy((void *)dst, src, bytes);
        return GPAP_OK;
    }
    gpap_status download(void *dst, gpap::GpuMem src, size_t offset, size_t bytes) override {
        std::memcpy(dst, (const char *)src + offset, bytes);
        return GPAP_OK;
    }
    gpap_status copy(gpap::GpuMem dst, gpap::GpuMem src, size_t bytes) override {
        std::memcpy((void *)dst, (const void *)src, bytes);
        return GPAP_OK;
    }
    gpap_status adopt(uintptr_t foreign, gpap::GpuMem *out) override {
        *out = foreign;
        return GPAP_OK;
    }

    bool has_kernel(const char *) const override { return true; }
    gpap_status run(const char *, int64_t, int64_t, std::initializer_list<gpap::GpuArg>) override {
        return GPAP_OK;
    }

  private:
    gpap::GpuMemory m_;
    Grant *grant_;
    std::map<gpap::GpuMem, int64_t> size_;
};

/* The argument `lowered` (above). */
int lowered(const gpap_formula *f, int32_t n) {
    Grant grant;
    grant.bytes = (int64_t)256 << 20;
    gpap::GpuMemory m;
    m.source = gpap::GpuMemory::GRANT;
    m.total = (int64_t)1 << 30;
    gpap_engine *e = nullptr;
    if (gpap::engine_create_on(f, nullptr,
                               std::unique_ptr<gpap::Gpu>(new HostMemory(m, &grant)),
                               &e) != GPAP_OK) {
        std::fprintf(stderr, "an engine on the plug: %s\n", gpap_last_error());
        return 2;
    }
    const int32_t calls[] = {1000, 10, 1000, 10, 600};
    for (int i = 0; i < 5; ++i) {
        if (i == 3) grant.bytes = grant.held / 4;
        std::vector<int32_t> lits;
        std::vector<int64_t> offsets = {0};
        for (int32_t c = 0; c < calls[i]; ++c) {
            lits.insert(lits.end(), {-(c + 1), c + 2, c + 3, n});
            offsets.push_back((int64_t)lits.size());
        }
        std::vector<int8_t> keep(lits.size());
        const gpap_status st = gpap_vivify(e, lits.data(), offsets.data(), calls[i], nullptr,
                                           keep.data(), nullptr);
        std::printf("%d %d %lld %lld %s\n", calls[i], (int)st, (long long)grant.held,
                    (long long)grant.bytes, st == GPAP_OK ? "-" : gpap_last_error());
    }
    gpap_engine_free(e);
    return 0;
}

}  // namespace

int main(int argc, char **argv) {
    /* A chain, (-i i+1 i+2) for i = 1 .. N-2: a row is about 33 KB, so memory binds the batch
     * before its cap does. */
    const int32_t n = 4000;
    std::vector<int32_t> lits, lens;
    for (int32_t i = 1; i + 2 <= n; ++i) {
        lits.insert(lits.end(), {-i, i + 1, i + 2});
        lens.push_back(3);
    }
    gpap_formula *f = nullptr;
    if (gpap_formula_from_clauses(n, lits.data(), lens.data(), (int32_t)lens.size(), &f) !=
        GPAP_OK) {
        std::fprintf(stderr, "the formula: %s\n", gpap_last_error());
        return 2;
    }
    if (argc > 1 && !std::strcmp(argv[1], "lowered")) {
        const int rc = lowered(f, n);
        gpap_formula_free(f);
        return rc;
    }
    long long source = 0, free_bytes = 0, total = 0;
    while (std::scanf("%lld %lld %lld", &source, &free_bytes, &total) == 3) {
        gpap::GpuMemory m;
        m.source = (gpap::GpuMemory::Source)source;
        m.free = free_bytes;
        m.total = total;
        gpap_engine *e = nullptr;
        if (gpap::engine_create_on(f, nullptr, std::unique_ptr<gpap::Gpu>(new HostMemory(m)),
                                   &e) != GPAP_OK) {
            std::fprintf(stderr, "an engine on the plug: %s\n", gpap_last_error());
            return 2;
        }
        const int64_t rows = gpap_check_chunk_size(e, (int64_t)1 << 40, 1);
        std::printf("%lld %d %lld %s\n", (long long)rows, (int)gpap_engine_batch_bound(e),
                    (long long)gpap_row_bytes(gpap_engine_num_long(e), n, gpap_engine_shift(e), 0),
                    rows > 0 ? "-" : gpap_last_error());
        gpap_engine_free(e);
    }
    gpap_formula_free(f);
    return 0;
}
