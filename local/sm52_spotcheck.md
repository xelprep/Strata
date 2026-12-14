# sm_52 codegen spot-checks, 2026-12-14

Run inside `nvidia/cuda:12.9.2-devel-ubuntu24.04` (the port's base image) from the
configure-only stage (`docker build -f local/Dockerfile --target engine-build
--build-arg COMPILE=0 .`), so the compile flags are exactly the port's:
`-DSTRATA_EXPERIMENTAL_SM60=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q6K_EXPERTS=ON
-DCMAKE_CUDA_ARCHITECTURES=52-real;52-virtual`, CUDA 12.9.2, host = 4-core VM
(no GPU, no card involved — this only tests that upstream's sources assemble for
Maxwell).

CMake's own evidence at configure time:

```
-- Strata: CUDA enabled, arch 52-real;52-virtual
CMake Warning at engine/cmake/backends/cuda.cmake:
  Building for sm_52 (Maxwell): community-tested on one reporter's Quadro
  M6000 only, no native half-precision arithmetic, CUDA 12.x toolkit required
  (docs/OLDER_GPUS.md).
-- Configuring done (2.7s)   80 CUDA objects in the build graph
```

The four highest-risk translation units — chosen because their sources contain
hand-written PTX that needs a newer arch (`barrier.cluster.*` is sm_90,
`enable_smem_spilling` is sm_100, `mma.sync`/`ldmatrix`/`cp.async` are sm_75/80)
and because `moe_ws_down.cu`'s packed-half PTX was what broke the 2026-11-01
build:

| object | rc | note |
|---|---|---|
| `strata_kernels.dir/src/kernels/cuda/verify_kernels.cu.o` | 0 | its sm_90 / sm_100 asm sits under `#if __CUDA_ARCH__ >= 900` and `__CUDACC_VER_MAJOR__ >= 13 && !defined(STRATA_EXPERIMENTAL_SM60)` |
| `strata_prefill.dir/src/prefill/kernels.cu.o` | 0 | `nvcc warning : Support for offline compilation for architectures prior to '<compute/sm/lto>_75' will be removed` — confirms we really are below 75; file has `__CUDA_ARCH__ < 700` and `STRATA_EXPERIMENTAL_SM60` paths |
| `strata_kernels.dir/src/kernels/cuda/dense_i8_tc.cu.o` | 0 | tensor-core int8 kernels; 16 arch guards, the sm_80 paths drop out |
| `strata_pf_own.dir/src/prefill/moe_fused_iq.cu.o` | 0 | the IQ expert kernels (the family that broke in 0.1.55); `__CUDA_ARCH__ >= 800` / `>= 750` branches, portable path compiled |

Full log: `sm52_spotcheck.log` (kept beside this file on the build box).

## Full stage-1 (all 150 build steps + component package)

Same box, same image, one flag more:
`docker build -f local/Dockerfile --target engine-build --build-arg COMPILE=1 .`
— log kept as `stage1_full.log`. Three runs, two real failures, then a pass.

**Run 1 — failed at step 81/150**, and not in any file I had patched:

```
[81/150] Building CUDA object CMakeFiles/strata_kernels.dir/src/kernels/cuda/vhead_bitplane.cu.o
engine/src/kernels/cuda/vhead_bitplane.cu(480): error: no instance of overloaded function
  "atomicAdd" matches the argument list
argument types are: (__shared__ double *, double)
```

`atomicAdd(double*)` needs sm_60; that accumulation has no arch guard while the rest of
the file is guarded (`STRATA_VHEAD_SM80`). → patch hunk 2 (CAS loop below
`__CUDA_ARCH__ >= 600`). Spot-compiling that one object afterwards: rc 0.

**Run 2 — everything compiled, packaging then refused:**

```
[150/150] Linking CXX executable strata
copied 3 libraries (932.8 MiB incl. data) to /stage; 7 system libraries left to the OS
refusing to package: a program or library looks for libraries in a folder of the build
machine (RUNPATH / RPATH), so a PC without them would not start it:
  strata: /usr/local/cuda-12.9/targets/x86_64-linux/lib
Build with -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_INSTALL_RPATH='$ORIGIN'
(see tools/packaging/elf_check.py).
```

Upstream's own `build_cuda_linux.sh:40` passes exactly those flags; its
`Dockerfile.src` (the file this port copies) never does. → added
`-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_SKIP_BUILD_RPATH=OFF '-DCMAKE_INSTALL_RPATH=$ORIGIN'`
to the configure line.

**Run 3 — passed, exit 0** (four-hunk patch + RPATH flags):

```
-- Strata: CUDA enabled, arch 52-real;52-virtual
CMake Warning ... Building for sm_52 (Maxwell): community-tested on one reporter's Quadro M6000 only
[81/150] Building CUDA object .../vhead_bitplane.cu.o      (only warning #177-D: unused function unpack_s4x4)
[150/150] Linking CXX executable strata                    383 s for the whole build
copied 3 libraries (932.8 MiB incl. data) to /stage; 7 system libraries left to the OS
(package_engine.py --verify <component> and binary_deps.py run in that same layer;
 the layer completed and the stage image was tagged, i.e. exit 0)
```

## What this does and does not prove

- **Proves:** upstream v0.2.30 compiles and links for sm_52 with our flags and our
  four hunks, and upstream's own packaging verifier (`package_engine.py --verify`,
  `binary_deps.py`) accepts the resulting sm_52 engine component. The 2026-11-01
  "ptxas refuses the weight-stationary experts" class of failure is not coming back.
  A 4-core/5 GB GPU-less box is enough to prove that in ~7 minutes — run it before the
  card PC builds anything.
- **Does not prove:** runtime behaviour on the card (the portable expert path's
  correctness, tokens/second, whether 64 GB host RAM covers the 196608-context KV plus
  the MTP drafter without eviction). That is the eGPU PC's job: first start, then a
  decode-rate and tool-streaming A/B against the running 0.1.55 image.
