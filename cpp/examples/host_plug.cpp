/* A host's own GPU plug, checked from the engine's side.
 *
 * A program that brings its own GPU layer implements gpap::Gpu over it and creates engines with
 * gpap::engine_create_on (include/gpap/gpu_api.hpp); mallob does, over its MGI layer. The plug
 * here forwards every call to GPAP's own plug for $GPAP_BACKEND (gpap::open_gpu) and records the
 * calls, which checks the contract a host relies on:
 *   1. an engine on the plug mines exactly what gpap_engine_create's engine mines;
 *   2. the engine reports the plug's own backend name;
 *   3. the engine makes the plug current before its first allocation;
 *   4. the automatic kernel choice follows the plug's resident_warps();
 *   5. a refused create (a NULL argument, a failed allocation) returns its status and a NULL
 *      engine, keeps the plug's message in gpap_last_error(), and destroys the plug once;
 *   6. the engine checks a host plug's clock as it checks its own: the same clock rate;
 *   7. a plug without the int64 word's kernels (a host that compiles bcp.cl once) refuses a
 *      formula that needs that word when the engine is created, naming the kernel;
 *   8. a change of the clauses uploads the change and not the formula, a plug without its kernels
 *      (or GPAP_SPLICE=0) gets the same engine from a rebuild, GPAP_SPLICE=check runs both and
 *      fails where they differ, a change whose launch fails keeps the old formula, and the engine
 *      counts every byte the plug gave it for the change.
 * One line per check; exit status 1 at the first that fails. tests/engine/test_host_plug.py
 * runs it.
 *
 *   ./build/gpap_host_plug [formula.cnf]     # default: a 7-variable formula with known answers
 */
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "gpap/gpap.h"
#include "gpap/gpu_api.hpp"

#define CHECK(cond, what)                                                                     \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "FAIL %s\n  %s:%d: %s\n  gpap_last_error: %s\n", what,       \
                         __FILE__, __LINE__, #cond, gpap_last_error());                       \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

namespace {

int g_destroyed = 0;            /* Recorder destructors that have run */

/* Forwards to GPAP's own plug and records what the engine asks of it. */
class Recorder final : public gpap::Gpu {
  public:
    std::vector<std::string> calls;     /* "make_current", "alloc", "run <key>" in call order */
    int64_t uploaded = 0;               /* bytes, since the caller last set it to 0 */
    std::string lacks;                  /* a kernel this plug says it does not have */
    std::string fails;                  /* a kernel whose launch this plug refuses */
    std::string spoils;                 /* a kernel whose first buffer this plug damages */
    const gpap_engine *watched = nullptr;   /* at a "splice" launch, note this engine's count */
    int64_t live = 0;                   /* bytes the plug has given and not got back */
    int64_t uncounted = 0;              /* at the last such launch, those it did not count */

    Recorder(std::unique_ptr<gpap::Gpu> inner, int32_t warps, int fail_alloc, bool clock,
             bool word64)
        : inner_(std::move(inner)), warps_(warps), fail_alloc_(fail_alloc), clock_(clock),
          word64_(word64) {}
    ~Recorder() override { g_destroyed++; }

    const char *backend() const override { return "host-recorder"; }
    const char *device_name() const override { return inner_->device_name(); }
    gpap_status make_current() override {
        calls.push_back("make_current");
        return inner_->make_current();
    }
    gpap_status memory(gpap::GpuMemory *out) override { return inner_->memory(out); }

    gpap_status alloc(size_t bytes, gpap::GpuMem *out) override {
        if (!take("alloc")) return GPAP_ERR_MEMORY;
        return given(inner_->alloc(bytes, out), bytes, out);
    }
    gpap_status alloc_rows(size_t rows, size_t row_bytes, gpap::GpuMem *out) override {
        if (!take("alloc")) return GPAP_ERR_MEMORY;
        return given(inner_->alloc_rows(rows, row_bytes, out), rows * row_bytes, out);
    }
    void free(gpap::GpuMem m) override {
        const auto it = given_.find(m);
        if (it != given_.end()) {
            live -= it->second;
            given_.erase(it);
        }
        inner_->free(m);
    }
    gpap_status zero(gpap::GpuMem m, size_t bytes) override { return inner_->zero(m, bytes); }
    gpap_status upload(gpap::GpuMem dst, const void *src, size_t bytes) override {
        uploaded += (int64_t)bytes;
        return inner_->upload(dst, src, bytes);
    }
    gpap_status download(void *dst, gpap::GpuMem src, size_t offset, size_t bytes) override {
        return inner_->download(dst, src, offset, bytes);
    }
    gpap_status copy(gpap::GpuMem dst, gpap::GpuMem src, size_t bytes) override {
        return inner_->copy(dst, src, bytes);
    }
    gpap_status adopt(uintptr_t foreign, gpap::GpuMem *out) override {
        return inner_->adopt(foreign, out);
    }

    bool has_kernel(const char *key) const override {
        return (word64_ || !std::strstr(key, ".p64")) && lacks != key && inner_->has_kernel(key);
    }
    gpap_status run(const char *key, int64_t n0, int64_t n1,
                    std::initializer_list<gpap::GpuArg> args) override {
        calls.push_back(std::string("run ") + key);
        if (!word64_ && std::strstr(key, ".p64")) {
            gpap::set_error("host-recorder: no int64 kernel '%s'", key);
            return GPAP_ERR_KERNEL;
        }
        if (fails == key) {
            gpap::set_error("host-recorder: launch of '%s' refused (injected)", key);
            return GPAP_ERR_KERNEL;
        }
        if (watched && !std::strcmp(key, "splice"))
            uncounted = live - gpap_engine_mem_held(watched, GPAP_MEM_ALL);
        const gpap_status st = inner_->run(key, n0, n1, args);
        if (st == GPAP_OK && spoils == key) return inner_->zero(args.begin()->mem, 4);
        return st;
    }
    double stated_clock_hz() const override { return clock_ ? inner_->stated_clock_hz() : 0.0; }
    int32_t resident_warps() const override { return warps_; }
    bool kernel_timeout() const override { return inner_->kernel_timeout(); }

  private:
    std::unique_ptr<gpap::Gpu> inner_;
    int32_t warps_;
    int fail_alloc_;                    /* refuse this allocation (1 = the first); 0 = none */
    bool clock_;                        /* state the inner plug's clock, or none */
    bool word64_;                       /* have the int64 word's kernels (.p64), or none */
    int allocs_ = 0;
    std::map<gpap::GpuMem, int64_t> given_;

    gpap_status given(gpap_status st, size_t bytes, const gpap::GpuMem *out) {
        if (st == GPAP_OK) live += given_[*out] = (int64_t)bytes;
        return st;
    }

    /* Record an allocation; false (and the message set) for the one to refuse. */
    bool take(const char *what) {
        calls.push_back(what);
        if (++allocs_ != fail_alloc_) return true;
        gpap::set_error("host-recorder: allocation %d refused (injected)", allocs_);
        return false;
    }
};

/* A Recorder over GPAP's own plug for $GPAP_BACKEND, device 0. Without `clock` it states none,
 * so an engine on it allocates nothing to check one and the n-th allocation is the engine's. */
std::unique_ptr<Recorder> recorder(int32_t warps = 0, int fail_alloc = 0, bool clock = false,
                                   bool word64 = true) {
    std::unique_ptr<gpap::Gpu> inner;
    CHECK(gpap::open_gpu(nullptr, 0, &inner) == GPAP_OK && inner, "open GPAP's own plug");
    return std::unique_ptr<Recorder>(
        new Recorder(std::move(inner), warps, fail_alloc, clock, word64));
}

/* (-1 2) (-1 3) (-2 -3) (-4 -5 6) (-6 7) (-6 -7), 7 variables: literals 1 and 6 fail on their
 * own; with -1 and -6 assumed, exactly the pairs (2,3) and (4,5) conflict. */
gpap_formula *tiny_formula() {
    const int32_t lits[] = {-1, 2, -1, 3, -2, -3, -4, -5, 6, -6, 7, -6, -7};
    const int32_t lens[] = {2, 2, 2, 3, 2, 2};
    gpap_formula *f = nullptr;
    CHECK(gpap_formula_from_clauses(7, lits, lens, 6, &f) == GPAP_OK, "build the formula");
    return f;
}

struct Mined {
    std::vector<int32_t> units;                 /* negated failed literals, sorted */
    std::vector<std::array<int32_t, 2>> pairs;  /* conflicting pairs after the units, sorted */
    bool unsat = false;
    bool operator==(const Mined &o) const {
        return units == o.units && pairs == o.pairs && unsat == o.unsat;
    }
};

/* Every k-subset of the free literals: the conflicting tuples, each and the list sorted. */
std::vector<std::vector<int32_t>> sweep(gpap_engine *e, int32_t k, bool *unsat) {
    gpap_probe *p = nullptr;
    CHECK(gpap_probe_combinations(e, nullptr, 0, k, nullptr, &p) == GPAP_OK, "probe sweep");
    gpap_probe_stats st{};
    gpap_probe_stats_get(p, &st);
    std::vector<std::vector<int32_t>> tuples;
    if (st.stop == GPAP_PROBE_UNSAT) {
        *unsat = true;
    } else {
        std::vector<int32_t> flat((size_t)st.conflicts * k);
        if (st.conflicts > 0)
            CHECK(gpap_probe_conflicts(p, flat.data(), st.conflicts) == GPAP_OK, "conflicts");
        for (int64_t i = 0; i < st.conflicts; i++) {
            std::vector<int32_t> t(flat.begin() + i * k, flat.begin() + (i + 1) * k);
            std::sort(t.begin(), t.end());
            tuples.push_back(t);
        }
        std::sort(tuples.begin(), tuples.end());
    }
    gpap_probe_free(p);
    return tuples;
}

/* Failed literals, assumed as units, then the conflicting pairs. */
Mined mine(gpap_engine *e) {
    Mined m;
    for (const auto &t : sweep(e, 1, &m.unsat)) m.units.push_back(-t[0]);
    std::sort(m.units.begin(), m.units.end());
    if (m.unsat) return m;
    if (!m.units.empty())
        CHECK(gpap_assume_units(e, m.units.data(), (int32_t)m.units.size()) == GPAP_OK,
              "assume the units");
    for (const auto &t : sweep(e, 2, &m.unsat)) m.pairs.push_back({t[0], t[1]});
    return m;
}

int index_of(const std::vector<std::string> &calls, const std::string &call) {
    const auto it = std::find(calls.begin(), calls.end(), call);
    return it == calls.end() ? -1 : (int)(it - calls.begin());
}

/* Fixpoint launches of each kernel width: [0] scalar (.w0), [1] WAVE (.w1). */
std::array<int, 2> fixpoint_runs(const std::vector<std::string> &calls) {
    std::array<int, 2> n{0, 0};
    for (const std::string &c : calls)
        if (c.rfind("run fixpoint", 0) == 0) n[c.find(".w1") != std::string::npos]++;
    return n;
}

void ok(const char *what) { std::printf("ok   %s\n", what); }

void check_same_results(const gpap_formula *f, bool known_answer) {
    gpap_engine *own = nullptr, *hosted = nullptr;
    CHECK(gpap_engine_create(f, nullptr, &own) == GPAP_OK, "an engine on GPAP's own plug");
    std::unique_ptr<Recorder> plug = recorder(0, 0, /*clock=*/true);
    Recorder *rec = plug.get();         /* owned by the engine from here on */
    CHECK(gpap::engine_create_on(f, nullptr, std::move(plug), &hosted) == GPAP_OK && hosted,
          "an engine on the host plug");
    const Mined a = mine(own), b = mine(hosted);
    CHECK(a == b, "1. the host plug's engine mines what gpap_engine_create's engine mines");
    if (known_answer) {
        const Mined want{{-6, -1}, {{2, 3}, {4, 5}}, false};
        CHECK(b == want, "1. the known answer");
    }
    std::printf("     %zu units, %zu pairs, unsat=%d on %s (%s)\n", b.units.size(),
                b.pairs.size(), (int)b.unsat, gpap_engine_backend(own),
                gpap_engine_device_name(own));
    ok("1. same results as gpap_engine_create");

    CHECK(std::strcmp(gpap_engine_backend(hosted), "host-recorder") == 0,
          "2. the engine reports the plug's backend name");
    ok("2. the engine reports the plug's backend name");

    const int current = index_of(rec->calls, "make_current");
    const int first_alloc = index_of(rec->calls, "alloc");
    CHECK(first_alloc >= 0 && current >= 0 && current < first_alloc,
          "3. make_current comes before the first allocation");
    ok("3. make_current comes before the first allocation");

    CHECK(gpap_engine_clock_hz(hosted) == gpap_engine_clock_hz(own),
          "6. the host plug's engine finds the clock gpap_engine_create's finds");
    std::printf("     clock %.0f Hz\n", gpap_engine_clock_hz(hosted));
    ok("6. the engine checks a host plug's clock as its own");
    gpap_engine_free(own);
    gpap_engine_free(hosted);
}

void check_kernel_choice() {
    gpap_formula *f = tiny_formula();      /* far below the WAVE clause threshold */
    for (const int32_t warps : {0, 1 << 20}) {
        std::unique_ptr<Recorder> plug = recorder(warps);
        Recorder *rec = plug.get();
        gpap_engine *e = nullptr;
        CHECK(gpap::engine_create_on(f, nullptr, std::move(plug), &e) == GPAP_OK, "create");
        /* A key names the packed word's layout: p32, or p64 for the int64 word (shift 32). */
        const std::string wave_key =
            std::string("fixpoint.") + (gpap_engine_shift(e) == 32 ? "p64" : "p32") + ".w1";
        if (!gpap_engine_auto(e) || !rec->has_kernel(wave_key.c_str())) {
            std::printf("skip 4. the kernel choice (a pinned kernel, or no WAVE kernel here)\n");
            gpap_engine_free(e);
            gpap_formula_free(f);
            return;
        }
        bool unsat = false;
        sweep(e, 2, &unsat);
        const std::array<int, 2> runs = fixpoint_runs(rec->calls);
        if (warps == 0)
            CHECK(runs[0] > 0 && runs[1] == 0, "4. no resident warps keep a small batch scalar");
        else
            CHECK(runs[1] > 0 && runs[0] == 0, "4. enough resident warps run a small batch WAVE");
        gpap_engine_free(e);
    }
    gpap_formula_free(f);
    ok("4. the kernel choice follows resident_warps()");
}

void check_refusals() {
    gpap_formula *f = tiny_formula();
    gpap_engine *out = nullptr;
    const auto refused = [&](gpap_status want, gpap_status got, int destroyed_before) {
        return got == want && out == nullptr && g_destroyed == destroyed_before + 1;
    };

    int before = g_destroyed;
    out = reinterpret_cast<gpap_engine *>(1);
    gpap_status st = gpap::engine_create_on(nullptr, nullptr, recorder(), &out);
    CHECK(refused(GPAP_ERR_ARG, st, before), "5. a NULL formula: ERR_ARG, no engine, plug freed");

    out = reinterpret_cast<gpap_engine *>(1);
    st = gpap::engine_create_on(f, nullptr, nullptr, &out);
    CHECK(st == GPAP_ERR_ARG && out == nullptr, "5. a NULL plug: ERR_ARG, no engine");

    before = g_destroyed;
    st = gpap::engine_create_on(f, nullptr, recorder(), nullptr);
    CHECK(st == GPAP_ERR_ARG && g_destroyed == before + 1, "5. a NULL out: ERR_ARG, plug freed");

    for (const int nth : {1, 3}) {
        before = g_destroyed;
        out = reinterpret_cast<gpap_engine *>(1);
        st = gpap::engine_create_on(f, nullptr, recorder(0, nth), &out);
        CHECK(refused(GPAP_ERR_MEMORY, st, before),
              "5. a refused allocation: its status, no engine, plug freed once");
        CHECK(std::strstr(gpap_last_error(), "refused (injected)") != nullptr,
              "5. the plug's message reaches gpap_last_error()");
    }

    std::unique_ptr<gpap::Gpu> none;
    CHECK(gpap::open_gpu("no-such-backend", 0, &none) == GPAP_ERR_ARG && !none &&
              std::strstr(gpap_last_error(), "no-such-backend") != nullptr,
          "5. open_gpu refuses an unknown backend by name");
    gpap_formula_free(f);
    ok("5. a refused create returns its status, a NULL engine and frees the plug once");
}

/* A plug with no .p64 kernel: the int64 word (pinned, shift 32) is refused at create with the
 * kernel named and the plug freed once; an int32 split (pinned, so $GPAP_SHIFT cannot move it)
 * runs on the same kind of plug. */
void check_no_word64() {
    gpap_formula *f = tiny_formula();
    gpap_engine_options wide{}, narrow{};
    wide.force_shift = 32;
    narrow.force_shift = 16;
    const int before = g_destroyed;
    gpap_engine *out = reinterpret_cast<gpap_engine *>(1);
    gpap_status st = gpap::engine_create_on(f, &wide, recorder(0, 0, false, false), &out);
    CHECK(st == GPAP_ERR_KERNEL && out == nullptr && g_destroyed == before + 1,
          "7. the int64 word on a plug without its kernels: ERR_KERNEL at create, plug freed");
    CHECK(std::strstr(gpap_last_error(), "fixpoint.p64.w0") != nullptr,
          "7. the refusal names the kernel");
    st = gpap::engine_create_on(f, &narrow, recorder(0, 0, false, false), &out);
    CHECK(st == GPAP_OK && out != nullptr, "7. an int32 split runs on such a plug");
    bool unsat = false;
    CHECK(!sweep(out, 1, &unsat).empty(), "7. and its sweep finds the failed literals");
    gpap_engine_free(out);
    gpap_formula_free(f);
    ok("7. a plug without the int64 kernels refuses that word at create, by name");
}

/* A change of the clauses: `n` pseudo-random clauses of three literals over 2,000 variables, one
 * of them out and the chain (-1 2) (-2 3) (-3 -1) in, so that literal 1 fails afterwards. */
void check_change() {
    const int32_t nv = 2000, n = 60000;
    std::vector<int32_t> lits, lens((size_t)n, 3);
    uint32_t x = 1;
    const auto next = [&x](uint32_t below) {
        x = x * 1664525u + 1013904223u;
        return (x >> 8) % below;
    };
    for (int32_t c = 0; c < n; ++c) {
        const int32_t a = 1 + (int32_t)next(600), b = 601 + (int32_t)next(600),
                      d = 1201 + (int32_t)next(800);
        lits.insert(lits.end(), {a, next(2) ? b : -b, d});          /* never false together */
    }
    gpap_formula *f = nullptr;
    CHECK(gpap_formula_from_clauses(nv, lits.data(), lens.data(), n, &f) == GPAP_OK, "build");
    const int64_t gone[] = {17};
    const int32_t in[] = {-1, 2, -2, 3, -3, -1}, in_lens[] = {2, 2, 2};
    if (!recorder()->has_kernel("splice")) {
        std::printf("skip 8. a change of the clauses (no kernels for it here)\n");
        gpap_formula_free(f);
        return;
    }
    /* On the device; on a plug that lacks a kernel for it; with the switch off; and both ways. */
    const struct {
        const char *lacks, *splice;
        bool spliced, rebuilt;
    } ways[] = {{"", nullptr, true, false}, {"splice", nullptr, false, true},
                {"", "0", false, true}, {"", "check", true, true}};
    const char *const set = std::getenv("GPAP_SPLICE");
    const std::string before = set ? set : "";
    for (const auto &way : ways) {
        if (way.splice) setenv("GPAP_SPLICE", way.splice, 1);
        else unsetenv("GPAP_SPLICE");
        std::unique_ptr<Recorder> plug = recorder();
        Recorder *rec = plug.get();
        rec->lacks = way.lacks;
        gpap_engine *e = nullptr;
        CHECK(gpap::engine_create_on(f, nullptr, std::move(plug), &e) == GPAP_OK, "create");
        bool unsat = false;
        if (way.spliced && !way.rebuilt) {
            rec->fails = "splice";
            CHECK(gpap_engine_update_clauses(e, gone, 1, in, in_lens, 3) == GPAP_ERR_KERNEL &&
                      std::strstr(gpap_last_error(), "refused (injected)"),
                  "8. a refused launch fails the change with the plug's message");
            int64_t next_id = 0;
            CHECK(gpap_engine_clause_ids(e, nullptr, &next_id) == GPAP_OK && next_id == n &&
                      gpap_engine_num_clauses(e) == n,
                  "8. and leaves the clauses as they were");
            CHECK(sweep(e, 1, &unsat).empty() && !unsat, "8. and the engine usable");
            rec->fails.clear();
        }
        if (way.spliced && way.rebuilt) {
            rec->spoils = "splice";
            CHECK(gpap_engine_update_clauses(e, gone, 1, in, in_lens, 3) == GPAP_ERR_ARG &&
                      std::strstr(gpap_last_error(), "differs from the rebuilt formula's"),
                  "8. GPAP_SPLICE=check fails the change where an array differs");
            rec->spoils.clear();
        }
        rec->uploaded = 0;
        rec->calls.clear();
        rec->watched = e;
        CHECK(gpap_engine_update_clauses(e, gone, 1, in, in_lens, 3) == GPAP_OK, "8. the change");
        std::printf("     %lld bytes uploaded for the change%s%s%s\n", (long long)rec->uploaded,
                    *way.lacks ? ", without its kernels" : "",
                    way.splice ? ", GPAP_SPLICE=" : "", way.splice ? way.splice : "");
        CHECK((index_of(rec->calls, "run splice") >= 0) == way.spliced,
              "8. the device builds the change where it should, and only there");
        CHECK(way.rebuilt ? rec->uploaded > 3ll * n * 4 : rec->uploaded < 4096,
              "8. a change uploads the change, a rebuild the formula");
        CHECK(sweep(e, 1, &unsat) == std::vector<std::vector<int32_t>>{{1}},
              "8. and literal 1 fails afterwards");
        if (way.spliced) {
            /* At a launch the engine does not count the new formula yet. Whatever else it leaves
             * out would grow with the change: so the rest of what it holds for the formula at the
             * end, its counters, is the same after a change of 3 clauses and one of 500. */
            const int64_t rest = gpap_engine_mem_held(e, GPAP_MEM_FORMULA) - rec->uncounted;
            std::vector<int64_t> many;
            for (int64_t id = 100; id < 600; ++id) many.push_back(id);
            CHECK(gpap_engine_update_clauses(e, many.data(), 500, nullptr, nullptr, 0) == GPAP_OK,
                  "8. a larger change");
            CHECK(gpap_engine_mem_held(e, GPAP_MEM_FORMULA) - rec->uncounted == rest,
                  "8. the engine counts the change's own buffers");
        }
        gpap_engine_free(e);
    }
    if (set) setenv("GPAP_SPLICE", before.c_str(), 1);
    else unsetenv("GPAP_SPLICE");
    gpap_formula_free(f);
    ok("8. a change of the clauses uploads the change, and a failed one keeps the formula");
}

}  // namespace

int main(int argc, char **argv) {
    std::printf("backend %s\n", gpap_backend() ? gpap_backend() : "(none)");
    gpap_formula *f = nullptr;
    if (argc > 1) {
        CHECK(gpap_formula_from_dimacs(argv[1], &f) == GPAP_OK, "read the formula");
    } else {
        f = tiny_formula();
    }
    check_same_results(f, argc <= 1);
    gpap_formula_free(f);
    check_kernel_choice();
    check_refusals();
    check_no_word64();
    check_change();
    std::printf("all checks passed\n");
    return 0;
}
