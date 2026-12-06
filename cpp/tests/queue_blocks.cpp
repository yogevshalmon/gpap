/* A driver for tests/engine/test_queue_blocks.py: the queue's block rule
 * (gpap::queue_next_block, cpp/src/queue_blocks.cpp) over calls read from stdin, one per line,
 * its answers on stdout. The rule is pure, so this exercises it with no device.
 *
 * `--constants`: prints  short_launch_s host_slice_lits watchdog_slice_s
 * In:  first last max_jobs last_s seconds_left (inf: none) watchdog (0 or 1) stop (0 or 1)
 * Out: the next launch's sets */
#include <cstdio>
#include <cstring>

#include "queue_blocks.hpp"

int main(int argc, char **argv) {
    if (argc > 1 && std::strcmp(argv[1], "--constants") == 0) {
        std::printf("%.17g %lld %.17g\n", gpap::kQueueShortLaunchS,
                    (long long)gpap::kQueueHostSliceLits, gpap::kQueueWatchdogSliceS);
        return 0;
    }
    long long first, last, max_jobs;
    double last_s, seconds_left;
    int watchdog, stop;
    while (std::scanf("%lld %lld %lld %lf %lf %d %d", &first, &last, &max_jobs, &last_s,
                      &seconds_left, &watchdog, &stop) == 7) {
        gpap::QueueWork w;
        w.first = first;
        w.last = last;
        w.max_jobs = max_jobs;
        w.last_s = last_s;
        w.watchdog = watchdog != 0;
        w.stop = stop != 0;
        std::printf("%lld\n", (long long)gpap::queue_next_block(w, seconds_left));
    }
    return 0;
}
