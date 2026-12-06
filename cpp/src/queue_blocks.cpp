/* The block rule (queue_blocks.hpp). */
#include "queue_blocks.hpp"

#include <algorithm>
#include <limits>

namespace gpap {

int64_t queue_next_block(const QueueWork &w, double seconds_left) {
    const int64_t cap = std::max<int64_t>(w.max_jobs, 1);
    if (w.stop || (!w.watchdog && seconds_left == std::numeric_limits<double>::infinity()))
        return cap;
    if (w.last <= 0) return std::min(std::max<int64_t>(w.first, 1), cap);
    const int64_t last = std::min(w.last, cap);
    if (w.last > w.first && w.last_s >= kQueueShortLaunchS) return last;
    if (8.0 * w.last_s >= seconds_left) return last;
    return last > cap / 8 ? cap : last * 8;   /* never past the cap, nor past int64 */
}

}  // namespace gpap
