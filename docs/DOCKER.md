# Running GPAP in Docker

> **Reader:** anyone who wants to run GPAP without installing its toolchain.

## What you need

- Linux on x86-64, or Windows with WSL2.
- An NVIDIA GPU of compute capability 8.0 or newer (Ampere or later), with a driver for CUDA 12.8
  or later.
- Docker with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
  This checks both:

  ```bash
  docker run --rm --gpus all ubuntu:24.04 nvidia-smi
  ```

The image runs the CUDA backend only. The OpenCL backend ([OPENCL.md](OPENCL.md)) is not in it
yet: it has no OpenCL runtime, and it builds the engine only where it sees a CUDA GPU
([issue 60](https://github.com/yogevshalmon/gpap/issues/60)).

## Build and run

```bash
docker build -t gpap .
docker run --rm --gpus all -v gpap-cache:/cache -v "$PWD:/data" -w /data gpap python my_script.py
docker run --rm --gpus all -v gpap-cache:/cache -v "$PWD:/data" -w /data gpap mine formula.cnf --out stronger.cnf
```

What follows the image name is a program (`python`, `bash`, `pytest`) or else a `gpap` command;
`gpap --help` lists them. `-v "$PWD:/data" -w /data` gives the command the
current directory; add `--user "$(id -u):$(id -g)"` to own what it writes.

The first run on a GPU compiles the engine for that GPU, in under a minute, because its kernels
are compiled for one GPU architecture. The volume at `/cache` keeps it for the next run. To check
the whole installation on your card:

```bash
docker run --rm --gpus all -v gpap-cache:/cache gpap pytest -q
```

## When something goes wrong

| message | what to do |
|---|---|
| `no NVIDIA GPU in this container` | add `--gpus all`; if the `nvidia-smi` check fails too, install the NVIDIA Container Toolkit and restart Docker |
| `a GPU is visible but its CUDA driver cannot open it` | run the `nvidia-smi` check above, and update a driver older than CUDA 12.8 |
| `GPAP needs compute capability 8.0 or newer` | the GPU is too old for GPAP |
| `the compile failed` | its log is under `/cache`; `GPAP_SKIP_BUILD=1` starts the container without compiling |

With Podman, request the GPU with `--device nvidia.com/gpu=all` instead of `--gpus all`.
