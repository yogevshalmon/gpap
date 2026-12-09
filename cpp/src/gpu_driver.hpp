/* GPAP's own GPU libraries, behind the public plug interface (gpap/gpu_api.hpp): what can be
 * asked of a library without an engine, which plug a new engine gets, and the clock check.
 * Internal: a host brings a plug, never a library (gpap::engine_create_on). */
#ifndef GPAP_GPU_DRIVER_HPP
#define GPAP_GPU_DRIVER_HPP

#include "gpap/gpu_api.hpp"

namespace gpap {

/* One GPU library: what can be asked of it without an engine. */
struct GpuDriver {
    const char *name;
    gpap_status (*open)(int device, Gpu **out);
    /* Gpu::memory for a device no engine holds (gpap_mem_available). */
    gpap_status (*memory)(int device, GpuMemory *out);
    /* Warps the device keeps resident (the WAVE dispatch's small-batch term); 0 = unknown. */
    int32_t (*resident_warps)(int device);
    /* Whether a watchdog kills the device's long kernels (a display GPU, WSL), so a queued call
     * stops its launches after a slice, or keeps them short where they cannot stop
     * (queue_blocks.hpp). A GPU the plug cannot ask counts as having one: the safe answer,
     * since a launch its watchdog kills loses the device. */
    bool (*kernel_timeout)(int device);
    /* How many devices the library sees; 0, with the error set, where it sees none. */
    int32_t (*count)();
    /* The device's name, total memory, compute units and compute capability (gpap.h,
     * gpap_device_info); free memory is Gpu::memory's, read by gpap_device_info_get. */
    gpap_status (*describe)(int device, gpap_device_info *out);
};

/* The plug new engines get: $GPAP_BACKEND = cuda (the default) or opencl, read on every call
 * so one process can open engines on both. NULL, with the error set, for any other value. A
 * libgpap built without CUDA (GPAP_WITH_CUDA=OFF) has opencl only, and it is the default there. */
const GpuDriver *gpu_driver();

/* `g`'s stated clock rate (Gpu::stated_clock_hz) if its clock counts at that rate, else 0,
 * from stamps of its "clock" kernel (runtime.cpp). The device reads its clock between the
 * host's time before a stamp's launch and after its download, and a window is two stamps: the
 * clock passes if it counts the time between the window's reads, which the host bounds however
 * long a launch waited; a window whose bounds are too far apart for that is tried again with a
 * longer gap, up to six. 0 means the device has no clock to stop a launch at, which is safe: a
 * clock that does not count where it should would let a launch a watchdog kills run on.
 * Leaves the last error as it found it. */
double check_clock_hz(Gpu *g);

/* The clock of device `device` of `driver`, as check_clock_hz finds it on `g`, a plug just
 * opened there by gpap_engine_create: checked once per backend, device and process, so only
 * the first engine on the device pays the check, before it holds a buffer, and never inside a
 * call, where the time would count against the call's deadline. One answer for every engine
 * on the device, whatever opened it later. A host's plug has no driver: engine_create_on checks
 * its clock with check_clock_hz, which costs nothing on a plug that states none. */
double device_clock_hz(const GpuDriver *driver, int device, Gpu *g);

extern const GpuDriver kCudaDriver;      /* gpu_cuda.cpp; only in a build with CUDA */
extern const GpuDriver kOpenClDriver;    /* gpu_opencl.cpp */

}  // namespace gpap

#endif /* GPAP_GPU_DRIVER_HPP */
