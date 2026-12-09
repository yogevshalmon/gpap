/* gpap::Engine::vivify — shorten clauses the formula implies.
 *
 *   build/gpap_vivify formula.cnf clauses.cnf [--window N] [--prefix] [--seconds S]
 *
 * `clauses.cnf` holds the clauses to shorten as DIMACS clause lines (literals, then 0). Each
 * must be implied by the formula, as a solver's learned clauses are. The engine tests a
 * clause's literals in the order written: literal l goes when "l true, every other literal
 * still in the clause false" propagates to a conflict, which proves that the clause without l
 * is implied too. The tests of all the clauses run on the GPU together, a row or two of engine
 * state a clause. The shortened clauses go to stdout as a DIMACS file, in the order given,
 * with what the call did in its comment lines.
 *
 *   --window N    the tests of N consecutive literals share one propagation (1 = none shared,
 *                 0 = the library's default). It changes the work, never the result.
 *   --prefix      the prefix rule instead: one pass over a clause, each literal read with the
 *                 kept ones before it false. Less work and usually a weaker result, also
 *                 sound; on one clause either rule may keep fewer literals.
 *   --seconds S   a time budget: the clauses the call did not reach come back as given.
 */
#include <gpap/gpap.hpp>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

// The clauses to shorten, flat as Engine::vivify takes them: clause i is
// lits[offsets[i] .. offsets[i+1]). Read here and not through gpap::Formula, which keeps a
// clause as a set (sorted, a repeated literal once): the walk tests the literals in the order
// written, so that order is part of the input. A 0 ends a clause, wherever the line ends.
static bool read_clauses(const char *path, std::vector<std::int32_t> &lits,
                         std::vector<std::int64_t> &offsets) {
    std::ifstream in(path);
    if (!in) return false;
    offsets.assign(1, 0);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == 'c' || line[0] == 'p') continue;
        std::istringstream tokens(line);
        std::int32_t lit = 0;
        while (tokens >> lit) {
            if (lit != 0) lits.push_back(lit);
            else offsets.push_back(static_cast<std::int64_t>(lits.size()));
        }
        if (!tokens.eof()) return false;    // not a literal: a word, or a number past int32
    }
    // A last clause with no 0 after it still counts.
    if (static_cast<std::int64_t>(lits.size()) > offsets.back())
        offsets.push_back(static_cast<std::int64_t>(lits.size()));
    return true;
}

// The shortened clauses as a DIMACS file: a clause keeps the literals whose flag is set, in
// the order it had, and what the call did goes in the comment lines above them.
static void print_shortened(const std::vector<std::int32_t> &lits,
                            const std::vector<std::int64_t> &offsets,
                            const gpap::VivifyOptions &opts, const gpap::VivifyResults &r,
                            std::int32_t num_vars, std::int32_t rows) {
    const gpap_vivify_stats &st = r.stats();
    if (opts.prefix)
        std::printf("c rule: the prefix rule\n");
    else if (opts.window == 0)
        std::printf("c rule: the walk, the default window\n");
    else
        std::printf("c rule: the walk, window %d\n", opts.window);
    // `walked` is below the clause count only when the budget cut the call. The clauses it
    // did not reach keep every literal, so the output is sound either way.
    std::printf("c walked %lld of %lld clauses on %d rows: %lld tests, %lld literals removed, "
                "%lld clauses shortened, %.3fs%s\n",
                static_cast<long long>(st.walked), static_cast<long long>(st.clauses), rows,
                static_cast<long long>(st.tests), static_cast<long long>(st.removed),
                static_cast<long long>(st.shortened), st.seconds,
                r.stop() == GPAP_PROBE_DEADLINE ? "  [cut by the budget]" : "");
    const std::size_t n = offsets.size() - 1;
    std::printf("p cnf %d %zu\n", num_vars, n);
    for (std::size_t c = 0; c < n; ++c) {
        for (std::int64_t j = offsets[c]; j < offsets[c + 1]; ++j)
            if (r.keep(static_cast<std::size_t>(j)))
                std::printf("%d ", lits[static_cast<std::size_t>(j)]);
        std::printf("0\n");
    }
}

// A flag's value into `opts`, or false when the text is not a number of the flag's kind (a
// whole number that fits int32 for --window). Whether the number is in range is the library's
// to say: a negative window or budget is refused there, with a message.
static bool set_option(const std::string &flag, const char *text, gpap::VivifyOptions &opts) {
    char *end = nullptr;
    errno = 0;
    if (flag == "--seconds") {
        opts.seconds = std::strtod(text, &end);
        return end != text && *end == '\0' && errno == 0;
    }
    const long window = std::strtol(text, &end, 10);
    opts.window = static_cast<std::int32_t>(window);
    return end != text && *end == '\0' && errno == 0 && opts.window == window;
}

int main(int argc, char **argv) {
    gpap::VivifyOptions opts;       // every default: the walk, the default window, no budget
    std::vector<const char *> pos;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--prefix") { opts.prefix = true; continue; }
        if (a != "--window" && a != "--seconds") { pos.push_back(argv[i]); continue; }
        // A flag that takes a value must say so when it does not get one (see sample.cpp).
        if (i + 1 >= argc || !set_option(a, argv[i + 1], opts)) {
            std::fprintf(stderr, "%s: %s needs a number\n", argv[0], a.c_str());
            return 2;
        }
        ++i;
    }
    if (pos.size() != 2) {
        std::fprintf(stderr, "usage: %s formula.cnf clauses.cnf [--window N] [--prefix] "
                             "[--seconds S]\n", argv[0]);
        return 2;
    }
    std::vector<std::int32_t> lits;
    std::vector<std::int64_t> offsets;
    if (!read_clauses(pos[1], lits, offsets)) {
        std::fprintf(stderr, "%s: cannot read clauses from %s\n", argv[0], pos[1]);
        return 1;
    }

    try {
        const gpap::Formula formula = gpap::Formula::from_dimacs(pos[0]);
        gpap::Engine engine(formula);
        // Such a formula implies every clause, the empty one included, and the library
        // refuses to vivify on it: there is no consistent state to test a literal from.
        if (engine.flush_conflict() || formula.trivially_unsat()) {
            std::fprintf(stderr, "formula is UNSAT on its own units: nothing to shorten\n");
            return 1;
        }
        const gpap::VivifyResults r = engine.vivify(lits, offsets, opts);
        // After the call the engine holds the rows the call ran on: one a clause, or two with
        // a shared window (one tests, one holds the shared propagation), up to what the device
        // runs at once.
        print_shortened(lits, offsets, opts, r, engine.num_vars(), engine.k());
    } catch (const gpap::Error &e) {
        std::fprintf(stderr, "gpap error: %s\n", e.what());
        return 1;
    }
    return 0;
}
