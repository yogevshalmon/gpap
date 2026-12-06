/* The block rule of a queued call: how many sets the next launch of a QueuedCall takes
 * (engine.cpp, QueuedCall::next_block).
 *
 * A launch ends with its slowest set, and a row that runs out of sets waits for it, so every
 * launch pays for its slowest set once (issue 89). The fewest launches are fastest, so a call
 * launches max_jobs sets every time, the first included, wherever time does not bound a launch:
 *  - with no time budget, on a device whose long kernels no watchdog kills: its launches then
 *    depend on its sets alone, never on the clock, so the call repeats them;
 *  - wherever its launches stop themselves (issue 94): a launch reads the device clock before
 *    each set it takes and takes none past its deadline, the caller's or a watchdog's slice
 *    (kQueueWatchdogSliceS), so a deadline sizes no launch (QueuedCall::launch).
 *
 * A call whose launches cannot stop (a device without a clock, or $GPAP_QUEUE_CLOCK=0) and whose
 * time matters, a budget or a watchdog, keeps the rule before issue 89 (PROBE_QUEUE_FINDINGS.md
 * §5, §12): the first launch takes the caller's chunk, so it is no longer than the chunk it
 * replaces; the second eight times the sets the first ran, if eight times its time fits what is
 * left of the deadline; later ones grow eightfold while launches take under kQueueShortLaunchS
 * and eight times the last launch fits what is left of the deadline. Growth starts from the sets
 * the last launch took, which a caller's cut can make fewer than its block. Sizing these
 * launches from counted work failed against a budget (PROBE_QUEUE_FINDINGS.md §13): how long a
 * launch runs does not follow from what it holds.
 *
 * Pure, with no device: the driver cpp/tests/queue_blocks.cpp exercises it
 * (tests/engine/test_queue_blocks.py). */
#pragma once

#include <cstdint>

namespace gpap {

/* What a queued call's launches did so far, and whether a watchdog bounds them. */
struct QueueWork {
    int64_t first = 0;      /* the caller's chunk: the first launch where time matters */
    int64_t last = 0;       /* sets the last launch took (0 before the first) */
    int64_t max_jobs = 0;   /* the most sets one launch may take */
    double last_s = 0;      /* seconds the last launch took */
    bool watchdog = false;  /* a watchdog kills the device's long kernels (a display GPU, WSL) */
    bool stop = false;      /* the call's launches stop themselves at their deadline (issue 94) */
};

/* Where time matters, blocks stop growing once a launch past the first chunk takes this long:
 * enough to hide a launch's fixed cost (PROBE_QUEUE_FINDINGS.md §5). */
constexpr double kQueueShortLaunchS = 0.05;

/* Where launches stop themselves, a launch on a device with a watchdog stops after this many
 * seconds and the next resumes it (QueuedCall::launch; $GPAP_QUEUE_SLICE overrides it). Half
 * the shortest common watchdog, Windows' two-second TDR, which WSL inherits, so the sets still
 * running at the slice's end have as long again to finish. Long enough that a launch's fixed
 * cost does not show, and that the fixpoint's rows keep their states, which every launch's end
 * resets (FIXPOINT_FINDINGS.md §8). */
constexpr double kQueueWatchdogSliceS = 1.0;

/* The sets the next launch takes, with `seconds_left` of the caller's budget (+infinity for
 * none, the only value that means none): max_jobs where the call's launches stop themselves or
 * neither a budget nor a watchdog bounds the call, else the rule above. Always in
 * [1, max(max_jobs, 1)]. */
int64_t queue_next_block(const QueueWork &w, double seconds_left);

/* A queued sweep fills a launch from its source this many literals at a time (probe.cpp,
 * sweep_on_queue), through one small 64-bit buffer it reuses, into the launch's 32-bit matrix.
 * The host memory a launch touches then follows the matrix it uploads: drawn whole, a launch of
 * max_jobs sets would first hold its literals at twice the width, in a buffer that grows by
 * doubling into fresh pages (PROBE_QUEUE_FINDINGS.md §13). */
constexpr int64_t kQueueHostSliceLits = 1 << 16;

}  // namespace gpap
