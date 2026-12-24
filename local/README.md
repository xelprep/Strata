# Local Maxwell (sm_52) build — not upstream

This folder holds the changes that run Strata on an older NVIDIA Maxwell card
(compute capability 5.2). They stay out of upstream: they live only on our fork
(xelprep/Strata), on `main`, under `local/`. Upstream never has a `local/` path,
so pulling upstream changes in never conflicts with this folder — one known
exception at the v0.2.30 sync, the root `.dockerignore` (upstream deleted it;
see "What changed at the v0.2.30 sync").

Status as of the v0.2.41 sync (2026-12-24): `maxwell.patch` is **five hunks in
five files, 108 lines**. All five gates are unchanged in content — only the
`terminal/setup.py` anchor drifted again (+22 since v0.2.39); `device.cu`,
`vhead_bitplane.cu`, `package_engine.py` and `qsa_attn_sm60.cuh` were not touched
by upstream in 0.2.40/0.2.41. Upstream closed one defect this port carried by
hand: `tools/docker/Dockerfile.src` now passes the `$ORIGIN` install-RUNPATH
flags itself (#11124). Upstream's
`maxwell_card()` / `maxwell_note()` pair in `terminal/setup.py` (quoting the
#3218 M6000 report) is still a warning only — the launch gate
(`gpu_problem()`: `arch < 75 and not (sm60_card(arch) and experimental_sm60())`)
still refuses arch 52 without hunk 3.

Gate 5 (forced by upstream at 0.2.37: `engine/src/kernels/cuda/qsa_attn_sm60.cuh`,
whose `__hfma2` does not compile below sm_53 — the first upstream change since
v0.2.30 that actually broke the sm_52 build) is still required and unchanged.
Four of the old patch's nine
hunks (all of the `CMakeLists.txt` ones) remain **dropped, obsolete** — see
below. Upstream's
`maxwell_card()` / `maxwell_note()` pair in `terminal/setup.py` (quoting the
#3218 M6000 report) is still a warning only — the launch gate
(`gpu_problem()`: `arch < 75 and not (sm60_card(arch) and experimental_sm60())`)
still refuses arch 52 without hunk 3.

## How it works: the five gates a stock upstream still has

| File (v0.2.30 path) | What it admits | Why upstream still needs it |
|---|---|---|
| `engine/src/core/device.cu` | runtime floor `kMinCc` 60 → 52 in the `STRATA_EXPERIMENTAL_SM60` build | CMake admits sm_52 (#3218) and `docs/OLDER_GPUS.md` advertises an sm_52 source build, but the compiled-in check still throws "needs compute capability 6.0 or newer" on the card the build was made for. Upstream bug: the documented sm_52 path cannot start |
| `engine/src/kernels/cuda/vhead_bitplane.cu` | compiles `vhead_prep_kernel` below sm_60 | **found by the v0.2.30 build, 2026-12-14:** line 480 does `atomicAdd` on a `__shared__ double`, and `atomicAdd(double*)` needs sm_60 — nvcc: "no instance of overloaded function \"atomicAdd\" matches the argument list". Every other arch-sensitive path in this file is gated (`STRATA_VHEAD_SM80`), this one is not. The patch routes arch < 600 through the standard 64-bit `atomicCAS` loop: same IEEE adds, and that accumulator was already unordered across threads |
| `terminal/setup.py` | `sm60_card()` admits arch 52 | it is the launch path's gate: `int(arch) < 75 and not (sm60_card(arch) and experimental_sm60())` refuses the card, so Control never selects the CUDA 12 engine for a Maxwell |
| `tools/packaging/package_engine.py` | a `variant=cuda12` engine package may carry `sm_52` machine code | the #3503 feed guard refuses to package a cuda12 build without sm_60/61/70. Our image packages its own engine component, so the guard has to know sm_52 is deliberate. The guard's condition gained a `shape != LING32_SHAPE` clause since the old patch |
| `engine/src/kernels/cuda/qsa_attn_sm60.cuh` (gate 5, needed from v0.2.37 on) | compiles the new Pascal GP100 attention TU for a Maxwell target | **found by the v0.2.39 build, 2026-12-22:** `cuda_fp16.h` declares `__hfma2` only for `__CUDA_ARCH__ >= 530`, and `qsa_decode_attn.cu` includes this file unconditionally → nvcc `error: identifier "__hfma2" is undefined` at 5 sites. The file is the sm_60 opt-in decode path (`STRATA_ATTN_SM60_HFMA2=1` / `..._HYBRID=1`), which this card never takes, so the gate gives arch < 530 a float-emulated `__hfma2` and every half-precision card keeps upstream's own instruction. First upstream change since v0.2.30 that broke the sm_52 compile |

Upstream parts we no longer patch (they arrived upstream, or the code is gone):

- **Arch policy** is now in `engine/cmake/backends/cuda.cmake`, not the root
  `CMakeLists.txt`: `_base LESS 52` is a fatal error, sm_52 prints
  "Building for sm_${_base} (Maxwell): community-tested on one reporter's
  Quadro M6000 only" and continues, and `STRATA_EXPERIMENTAL_SM60` is turned on
  by the build line for any arch below 75. Nothing to patch.
- **The weight-stationary experts are deleted upstream.** The four CMake hunks
  of the 2026-11-02 patch existed because `moe_ws_down.cu` emitted packed-half
  PTX (`hfma2`/`hadd2`) that ptxas refuses below sm_53. In v0.2.30 only
  `engine/include/strata/prefill/moe_ws.hpp` is left and no build file compiles
  it, so the skip has nothing to skip. Experts now go through
  `moe_fused.cu` / `moe_fused_iq.cu`, which carry their own
  `__CUDA_ARCH__ >= 800 / >= 750` branches, and `prefill/kernels.cu` has
  `STRATA_EXPERIMENTAL_SM60` and `__CUDA_ARCH__ < 700` paths of its own.

## What changed at the v0.2.30 sync

- Fork base was `c62d5e3` (2026-10-31, v0.2.9). Upstream is at v0.2.30, engine
  `project(strata VERSION 0.1.79)` — 6,464 commits later. The tree was split
  into `engine/ terminal/ tools/ app/ notices/`.
- Old paths → new: `setup.py` → `terminal/setup.py`;
  `src/core/device.cu` → `engine/src/core/device.cu`;
  `packaging/package_engine.py` → `tools/packaging/package_engine.py`;
  the source-build Dockerfile → `tools/docker/Dockerfile.src`; docker assets →
  `tools/docker/` (entrypoint, healthcheck, wrapper, compose examples).
- Upstream deleted the root `.dockerignore` and moved to a per-Dockerfile ignore
  (`tools/docker/Dockerfile.src.dockerignore`). This port has its own,
  `local/Dockerfile.dockerignore`, which Docker picks up automatically for
  `-f local/Dockerfile` and **keeps `local/` in the context** (stage 1 COPYs
  `local/maxwell.patch`, stage 2 applies it).
- `local/Dockerfile` is a port of the new `tools/docker/Dockerfile.src`; every
  delta is marked `# MAXWELL:`. Compare on the next sync with
  `diff -u tools/docker/Dockerfile.src local/Dockerfile`.
  Added for the port: build-arg `COMPILE=0` (configure only — see Build), the
  per-folder stage-1 COPY list (upstream uses `COPY . .`), and
  `BUILD_HY4=0 BUILD_INKLING=0 BUILD_LING32=0` plus
  `-DSTRATA_BUILD_HY4_FLASH=OFF`: those shape runners are built for newer
  architectures upstream validates and their CMake scripts pull in tensor-core
  sources we do not want on sm_52. The picture reader is different: we build it,
  but as the CPU tower — same ARG block keeps `BUILD_VISION=1` and the vision
  configure drops upstream's `-DSTRATA_VISION_CUDA=ON`/CUDA-arch flags. The
  default tower is portable AVX2 C++ with runtime kernel dispatch (verified
  compiling 17/17 on the same CUDA base image, linking only system libs), and
  upstream runs the CPU reader on any card below 24 GB anyway — the 12 GB Titan
  X is exactly that case. BUILD.json records `"vision_reader": "cpu"` instead of
  `vision_archs`, and the package call passes `--allow-stale-vision` because
  that guard exists to catch GPU-compiled readers missing an arch; a CPU tower
  has no GPU kernel to go stale.
- The configure line carries
  `-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_SKIP_BUILD_RPATH=OFF '-DCMAKE_INSTALL_RPATH=$ORIGIN'`,
  which upstream's `Dockerfile.src` does **not** pass. Its own packaging scripts do
  (`tools/packaging/build_cuda_linux.sh:40`, `build_split_cuda.sh:23`) and
  `tools/packaging/elf_check.py` requires it: without those flags the linked engine
  keeps a RUNPATH pointing into the build container's CUDA folder and
  `package_engine.py` refuses the package ("looks for libraries in a folder of the
  build machine, so a PC without them would not start it"). Found by the v0.2.30
  build; the same failure would hit anyone building upstream's `Dockerfile.src`.
- The old `terminal-src/` staging dance is gone: it existed because the port had
  to stage files the root `.dockerignore` hid. With a per-Dockerfile ignore list
  and explicit COPY lists there is nothing to stage, and stage 2 keeps
  `COPY . /src/` exactly like upstream.
- Stage 1 applies the patch with
  `git apply --include='engine/*' --include='tools/*'`, **not** `patch -p1`:
  stage 1's file set deliberately omits `terminal/setup.py` (so a Terminal-only
  upstream change does not recompile the engine), and a whole-file `patch -p1`
  dies on the hunk whose file is not in the stage. Ubuntu's `patch` has no
  `--exclude`. Stage 2 (full context) applies the whole patch with `patch -p1`.

## What changed at the v0.2.41 sync (2026-12-24)

- Merged bare tag `v0.2.41` (b931c3063) over `v0.2.39`: **81 commits, 253 files,
  +27,722 / −2,855** (0.2.40 in between was a DeepSeek-catalog hotfix that kept
  the 0.1.91 engine). No conflicts; `maxwell.patch` still applied at fuzz 0 with
  one anchor drift (`setup.py` +22), regenerated mechanically.
- **Engine 0.1.91 → 0.1.93** (`project(strata VERSION 0.1.93)` in
  `engine/CMakeLists.txt`).
- **Upstream closed one defect this port reports** (the RPATH item in "gates we
  report"): `tools/docker/Dockerfile.src` now passes
  `-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_INSTALL_RPATH='$ORIGIN'` itself
  (#11124). Our Dockerfile keeps the third flag (`SKIP_BUILD_RPATH=OFF`); the
  packaging check has never complained with all three.
- **Engine wins that reach our geometry build** (flash_next core/program paths,
  not the model families we never compile):
  - **Unified startup pass (#11036)**, on by default (`STRATA_UNIFIED_STARTUP=0`
    kills it): one whole-layer drive read feeds the GPU expert cache *and* the
    RAM complement during `pin_cache_complement`, instead of two full passes.
    Its gate (single GPU, unbuffered file tier, resident RAM experts, profile
    fill, no stages) matches this deployment exactly, so every llamaswap restart
    pays one load pass instead of two (~7 s claimed on newer cards).
  - **PCIe link probe wake-up (#10852)**: `probe_pcie_h2d_gbps` pumps a 256 MiB
    DMA train when a cold link reads < 10 GB/s, instead of idly sleeping while
    ASPM/P8 keeps the link downclocked. The probe's reading steers hybrid
    expert scheduling, so this matters on an eGPU link.
  - **Mid-PCIe hybrid threshold (#11104)**: on 10–20 GB/s links the CPU-pool
    self-calibration now demands `link >= 1.50 × cpu_gbs` before dropping to
    pure-DMA, keeping a competitive CPU pool in hybrid decode instead of
    surrendering to a bare DMA-only path.
  - **SSD conversation-spill watchdog (#11116)**: multi-GB parked-conversation
    writes/flushes report progress to the serve watchdog instead of timing out
    at 60 s (foreground spills and requests waiting on `spill_writer` only).
  - **`--spec` drafter pin honored even when base args omit `--spec`** (#11127).
  - **dflash2 QSA selection row staging (#10809)**: the drafter now copies a
    cross-device QSA row into its own buffer and clamps `sel_cap` to 2064; on a
    single GPU the row is detected as local and used directly, so behavior is
    unchanged here apart from +8 KB of drafter VRAM.
  - **STRATA_L3_PF auto-off on mixed hybrid P+E CPU pools (#11117)** — no effect
    on a uniform-core P52 (classification only).
- **Serve wins**: raw-prompt **`POST /v1/completions`** (#11115, streaming +
  non-streaming, SSE error frames covered by `test_stream_errors`) — note the
  legacy `/completion` lane is still hy4-flash-only by design, so a drafting-on
  Maxwell deployment still 404s there and `/v1/completions` is the raw lane now;
  run-config `max_tokens` as a published default answer cap in `/v1/models` +
  `/props` (#11113, unset here = no change); `engine_binary()` expands
  `component:` references so feature probes read the real binary (#11095);
  `--prompt-cache-spread` no longer injected into shape engines (#11110/#11095);
  BYIELD skipped only for Glimmer (#10851); OpenCC opt-in output filter, web-UI
  redesign, tool-name collision guards — all serve-layer, no engine requirement.
- **Zero value here (not compiled, other model families)**: everything under the
  "Qwen4 engine 0.1.93" headline is `strata-q4-lite` (Qwen4-35B-A3B) packaging +
  its AMD/Intel/Metal kernels; Muse-Glimmer (incl. its new sm_70/sm_86 CUDA
  TUs, aspect-ratio vision, Volta speedups), NemoChonk, DeepSeek-V4.1-Flash,
  SYCL/Metal/HIP trees. `STRATA_BUILD_GLIMMER` (and the NemoChonk options) stay
  **OFF** in `engine/CMakeLists.txt`, so those new `.cu`/`.cuh` files never enter
  our build; the vision tower diff is HIP/Windows link flags + a `--help` string
  (CPU tower unchanged). The sm_86 `STRATA_PF_GEMM_W8A8` opt-in removal (#10804)
  sits in the sm_86 default block — Maxwell defaults untouched.
- **Watch item for the card**: unified startup is new engine behavior on our
  exact gate; if load or residency looks wrong, set `STRATA_UNIFIED_STARTUP=0`
  in the run config to restore the 0.2.39 two-pass flow (per-launch kill switch,
  no rebuild). Also compare `/metrics.engine` `pcie_frac` + `expert_cache_mib`
  + `arena_mib` against the 0.2.39 values after the bump: the probe/hybrid
  changes (#10852/#11104) steer CPU-vs-DMA expert scheduling from the link
  reading, so a shift there is expected, not a regression.

## What changed at the v0.2.39 sync (2026-12-22)

- Merged bare tag `v0.2.39` (4258c7b21) over `v0.2.35`: **196 commits, 1267
  files, +376,760 / −21,702**, no conflicts (tags `v0.2.36`, `v0.2.36.1`,
  `v0.2.37`, `v0.2.38`, `v0.2.39` all fetched; upstream's release pages carry no
  notes, so the compare diff is the changelog).
- **Engine 0.1.85 → 0.1.91** (component `0.1.91-linux-x86_64-cuda-cuda12`).
- **Gate 5 was forced** (see the table): 0.2.37's `qsa_attn_sm60.cuh` broke the
  sm_52 compile. Without it the full stage-1 build stops at
  `qsa_decode_attn.cu.o` with `identifier "__hfma2" is undefined` (5 sites). A
  static scan says this is the only new file exposing half2 arithmetic below
  sm_53 — `q4s_expert.cu`, `iq_kernels.cu`, `moe_p1a.cu` and
  `qsa_prompt_attn.cu` all sit inside `__CUDA_ARCH__ >= 750/800` branches.
- **Why the tag is worth taking** (all serve-side, model-family-agnostic, so it
  applies to our `qwen3.8-flash-next` route):
  - `WrittenCalls` (`serve/frontend.py`, 0.2.37, on by default): keeps the exact
    text and the written order of a model's tool-call argument values
    (`True` vs `true`, `1.50`, `{"a":1}`) and re-renders history with them, so a
    multi-turn tool conversation stops drifting from what the model wrote.
  - OutputParser closing-think-tag hardening: a quoted, backtick-fenced or
    fenced-code closing tag inside reasoning no longer ends reasoning, a real
    special closing token ends it immediately, and `<tool_call>` inside
    reasoning no longer hijacks a call (#10639); plus closing-tag stub and
    markup-retry fixes.
  - `reasoning_loop_recovery` extended: repeated-reasoning detection wraps up the
    thinking, resumes it with the low-effort instruction, or ends as `length` —
    and the new line "the reply reached max tokens while still thinking, so it
    has no answer: a thinking budget (`reasoning_budget_tokens`)" is exactly the
    advice our `finish_reason: length` with zero content symptom needs.
  - `serve/server_parts/openai_api.py`: the streamed tool-call merge no longer
    concatenates strings per chunk (O(N) part lists) — matters for long
    escape-heavy argument payloads.
  - Vision: `all_cached(..., strict=True)` (#10715) validates **every** picture
    before starting the encoder, so a bad `data:` URL is a 400 instead of a
    reader start; `has_vision()` reporting fix; `lazy_load` allowed with vision;
    `IMAGES_GPU_ENCODER_MIN_VRAM_GB = 23.0` now encodes the "12–16 GB card gets
    the CPU encoder" rule we already ship.
  - Serving visibility: per-slot `RESUME` prefill progress and admission retry
    across busy slots (extends 0.2.35's #10201 queue-wait logging).
  - **`prometheus.py` fixes a gauge that was misleading us**: at 0.2.35
    `strata_slots{state="generating"}` counted only `idle`/`reading`/`generating`
    while `server.py` also reports slots in state `decoding`, so the board saw
    zero active decode. 0.2.39 counts `("generating", "decoding")`.
  - Robustness: `lifeline.py` no longer dies on a locale that prints high bytes,
    `oomd_pacer.py` understands container/cgroup pressure, SSE/poll recovery
    hardened, `structured.py` JSON-Pointer `$ref` fix (URL-decode + array index),
    `continue_final_message` and `preserve_thinking` passthrough.
- **No value for us, and none of it is compiled:** the NemoChonk/ncx family and
  its DMTP-5 drafting defaults (RTX 5090 / RTX PRO 6000 / RDNA4 only),
  Muse-Glimmer, DeepSeek-V4.1-Flash, SYCL/Metal/HIP/RDNA kernel work, Fast
  Partial-MTP, and the new Pascal/Volta DP4A kernels (sm_60/61/70 — Maxwell is
  excluded). The new `engine/src/backends/cuda/provider.hpp` arch table knows
  `Tuning::maxwell` but gates its route tables on cc 120 / 170 SMs: a Maxwell
  classification, not a Maxwell route.
- Unchanged in this window, so nothing else in the port moved:
  `tools/docker/Dockerfile.src` (byte-identical v0.2.30 → v0.2.39),
  `tools/docker/entrypoint.sh` (our `MODEL`/`FAMILY`/`CONTEXT`/`VISION` contract),
  `engine/src/core/arch_defaults.cpp`, and `terminal/serve/chat_template.jinja`.

## What changed at the v0.2.35 sync (2026-12-19)

- Merged bare tag `v0.2.35` (1503ce9f3) over `v0.2.34` — upstream 595 commits
  ahead, no conflicts (the fork delta is `local/` only).
- ~95% of the delta is **NemoChonk** (a new Mistral-tekken engine family: ~100k
  engine lines, INT8 / block-scaled expert kernels for sm_70+/sm_120/RDNA/Metal/
  SYCL, serve dialect + tokenizer). Both options `STRATA_BUILD_NEMOCHONK` and
  `STRATA_BUILD_NEMOCHONK_PACK` are **OFF** by default in `engine/CMakeLists.txt`:
  the image compiles none of it, no new gate needed. The new `wmma` stubs below
  sm_70 live inside those never-built files.
- Non-NemoChonk engine changes are AMD/HIP (gfx11, hip_compat, RDNA defaults)
  and a q4s pinned-tier retry on CUDA — none on our CUDA+GGUF decode path; no
  non-NemoChonk `.cu` file changed at all.
- Why sync anyway (same tag, serve layer): #10174 a tool call written right
  behind prose inside reasoning is parsed as a call (was: plain text); #10203 a
  call with no `</parameter>`/`</function>` closers is recovered (was: text,
  turn stops); #10201 the `done:` line names who ended the request, why and
  when, and a request that queued >2 s for the engine now logs its wait — the
  n8n stall hunt's missing instrumentation; plus explicit `min_p: 0` reaches
  the engine and `service_tier` from OpenAI-style clients is accepted.
- Gates: content unchanged, 82 lines, `terminal/setup.py` re-anchored only
  (+15). Round-trip verified on the merged tree: `patch -p1 --fuzz=0`,
  `git apply --check` (whole patch and the stage-1 subset).
- `tools/docker/Dockerfile.src` byte-identical v0.2.30 → v0.2.35, so
  `local/Dockerfile` keeps version references only.
- Engine version 0.1.84 → 0.1.85 (component `0.1.85-linux-x86_64-cuda-cuda12`).

## What changed at the v0.2.34 sync (2026-12-18)

- Merged bare tag `v0.2.34` (eb6613fa6) over `v0.2.30` — upstream was 114
  commits ahead of the fork's merge point; no conflicts at all this time (the
  `.dockerignore` exception from the v0.2.30 sync is long settled).
- All four gates are still required and unchanged; only line anchors drifted
  (see Status above). Regenerated, round-trip-checked against a clean
  `v0.2.34` archive with `patch -p1 --fuzz=0` and `git apply --check`.
- `tools/docker/Dockerfile.src` is byte-identical between v0.2.30 and v0.2.34,
  so `local/Dockerfile` only needed version references updated.
- Upstream's biggest new CUDA surface since v0.2.30 is sm_80+-only PTX
  (`cp.async`, `ldmatrix`, `mma.sync` s8/bf16/tf32, `__dp4a` in the q4lite /
  qsa / dflash2 / gdn paths). Audited the changed `.cu/.cuh` files: these
  arrive with `__CUDA_ARCH__ >= 610/700/800/890/900` branches and fallbacks
  (q4lite routes every `__dp4a` through a `q4_dp4a` wrapper), and our build
  line still keeps `BUILD_HY4=BUILD_INKLING=BUILD_LING32=0`.
  Confirmed by the full stage-1 compile below.
- Vision follow-up (same day): the port now ships the CPU picture reader —
  `BUILD_VISION=1` with the CUDA flags removed from the vision configure,
  `VISION=on` default in compose (see the delta notes above). Verify after a
  start: `/health` says `"images": true`, and the model answers an image turn.
- `terminal/setup.py` gained `maxwell_card()`/`maxwell_note()` (#3218): setup
  tells Maxwell owners the engine must be built from source and quotes the
  M6000 report (~22 t/s, 1-bit Qwen3.8-Flash-Next). Informational only —
  hunk 3 stays.

## Sync flow (and how the fork stays updated on GitHub)

GitHub's "Sync fork" button cannot be used: the fork carries commits upstream
does not have. Keep the remote and merge by hand.

    git remote add upstream https://github.com/Niko1221/Strata.git   # once
    git fetch upstream --tags
    git rev-parse 'v0.2.30^{commit}'   # the commit behind the tag: 68d642db5... (a bare
                                       # `git rev-parse v0.2.30` shows the annotated tag object)
    git merge v0.2.30                 # TAGS merge by bare name: --tags puts them in refs/tags,
                                      # there is no refs/remotes/upstream/<tag>; the `upstream/`
                                      # prefix is only for branches (git merge upstream/main)
    # if the fetch says "would clobber existing tag": git fetch upstream --force --tags
    # one conflict expected: DELETED by upstream / MODIFIED by us: .dockerignore
    git rm .dockerignore              # take upstream's deletion; local/Dockerfile.dockerignore replaces it
    git commit                        # finish the merge
    docker build -f local/Dockerfile --target engine-build --build-arg COMPILE=0 .   # patch + configure check
    git push origin main

`git push` is what updates the fork on GitHub; nothing on github.com needs to be
clicked. Merge a tag rather than `main` when you want the build to be
reproducible; `main` moves ~100 commits a day.

## Build

    git pull
    # 1. the 2-minute check: patch applies, CMake accepts arch 52 (prints the
    #    "Building for sm_52 (Maxwell)" warning), no compile
    docker build -f local/Dockerfile --target engine-build --build-arg COMPILE=0 .
    # 2. the real build (engine + Terminal + runtime image)
    docker build -t strata-maxwell:0.2.41 -f local/Dockerfile \
        --build-arg STRATA_COMMIT=$(git rev-parse HEAD) .

Run with `local/compose.yml` (copy `local/compose.env.example` to `local/.env`,
and put `local/.env` in `.gitignore`).

What each failure means:

- `git apply --check ...` fails → upstream moved a hunk. Regenerate (below).
- `refusing to package the cuda12 engine without sm_60, sm_61 or sm_70` → the
  #3503 guard moved or changed again: re-anchor hunk 4 in
  `tools/packaging/package_engine.py`.
- the engine starts and exits with "needs compute capability 6.0 or newer" →
  hunk 1 (device.cu) did not apply, or a different component package got picked.
- the Terminal calls the card "not supported" / never picks the CUDA 12 engine →
  hunk 3 (`sm60_card`).
- `no instance of overloaded function "atomicAdd" matches the argument list` in a
  device compile → hunk 2's pattern: an sm_60+ atomic or intrinsic in a kernel that
  is not arch-gated. Wrap it in a `__CUDA_ARCH__ < 600` branch (CAS loop, or the
  `__ldg`/`__match_any_sync` guard style the rest of the file uses).
- `refusing to package: a program or library looks for libraries in a folder of the
  build machine (RUNPATH / RPATH)` → the three `CMAKE_*RPATH*` configure flags are
  missing from stage 1's cmake line.
- ptxas errors in stage 1 (the 2026-11-01 failure mode: "Feature 'f16 arithemetic
  and compare instructions' requires .target sm_53 or higher") → an upstream
  kernel that is not arch-gated. Do not paper over it locally: post the exact
  file + error. `docs/OLDER_GPUS.md` invites Maxwell run reports, and upstream
  gates these paths properly elsewhere, so it is a one-liner for them.

## Verified / not verified at the v0.2.41 sync (2026-12-24, on the 6-vCPU VM — not on the card)

Verified:

- `patch -p1 --dry-run --fuzz=0` → five `checking file` lines, exit 0 (only the
  `setup.py` hunk offset, +22); `git apply --check` (whole patch) and the
  stage-1 subset (`--include='engine/*' --include='tools/*'`) both clean on a
  clean merged tree; patch regenerated mechanically from the merged tree
  (108 lines, 6 hunks).
- Config check (`--build-arg COMPILE=0`): `-- Strata: CUDA enabled,
  arch 52-real;52-virtual` + the "Building for sm_52 (Maxwell)" warning.
- Engine compile for arch 52: `ninja -k 0 -C build strata` inside the config-check
  stage → 153/153 targets, exit 0, zero failures (only nvcc #177-D
  unused-function warnings in `iq_kernels.cu`). The changed risky TUs
  (`iq_kernels.cu`, `i8_expert.cuh`) are comment-only diffs; all new
  Glimmer/NemoChonk/dsv41 CUDA TUs are behind `STRATA_BUILD_GLIMMER=OFF` and
  friends, so they never enter the compile.
- Full image `strata-maxwell:0.2.41` (exit 0): component
  `0.1.93-linux-x86_64-cuda-cuda12` with `strata` + `strata-vision` +
  `BUILD.json {"version": "0.1.93", "archs": "52", "vision_reader": "cpu"}`,
  `package_engine.py --verify` + `binary_deps.py` pass per component dir, and the
  stage-2 ldd loop resolves every ELF inside the image.
  `/opt/strata/terminal/COMMIT` = `7d74f2a32…` (the tree built legitimately
  predates the docs-only commit that names this sync).
- Serve tests on the merged tree (writable copy of `terminal/`, previous image's
  bundled python): `test_server` 542 OK (1 skipped), `test_responses` 79 OK
  (1 skipped), `test_frontend` 44 OK; the tool/parser/reasoning group
  (`test_tool_args_as_written`, `test_native_tool_parser`,
  `test_parser_bare_reasoning_call`, `test_parser_inline_reasoning_call`,
  `test_parser_think_end_quotes`, `test_reasoning_loop_recovery`,
  `test_reasoning_rescue`, `test_reasoning_tools`, `test_restore_reasoning`) and
  the delta's own files (`test_stream_errors` incl. the new `/v1/completions`
  SSE cases, `test_parallel_yield`, `test_pass2_serve_fixes`,
  `test_dsv41_parallel`, `test_opencc_filter`, `test_shape_prompt_cache_spread`,
  `test_engine_binary`, `test_web_*`, `test_has_vision`) — ~760 tests green in
  total across 26 modules.
- Two failures, neither ours:
  1. `test_dsv41_1214::test_kind_auto_wires_engram_dspark_and_vision_mode` →
     `ModuleNotFoundError: strata_tokenizer` — the test needs the DeepSeek
     tokenizer component, which this image does not build. Packaging artifact of
     running a dsv41 test in a Maxwell/qwen image, reproduced identically with
     the runtime image's own bundled python.
  2. `test_monitor::test_page_and_relative_assets_are_served` →
     `assertNotIn("innerHTML", script)` fails because the 0.2.41 Web-UI redesign
     put a *static* `b.innerHTML = '<span class="row">…'` scaffold at
     `terminal/serve/web/monitor.js:89`. Genuine upstream test failure at their
     own tag (the same assertion still sits in `test_monitor.py:243` on upstream
     `main`, 11 commits past the release). Web-UI only; our API lanes are
     unaffected. Worth reporting upstream.

Not verified (needs the card):

- No on-card run: load/startup behavior of the unified startup pass (#11036),
  the PCIe probe wake-up (#10852) and the mid-PCIe hybrid threshold (#11104) on
  the eGPU link; decode/prefill deltas vs the 0.2.39 image (controlled A/B = flip
  `STRATA_IMAGE` and re-run `scripts/stream_probe.py`).
- `/v1/completions` (#11115) answering on the live server, and that
  `/health images:false` / `modalities.vision false` stay as the owner intends
  with `VISION=off`.

## Verified / not verified at the v0.2.39 sync

Verified 2026-12-22 on the 6-vCPU build VM (no GPU), against the merged
`sync-v0.2.39` tree — not on the card:

- the **five** hunks apply with `patch -p1 --dry-run --fuzz=0` and with
  `git apply --check` (whole patch and stage-1 subset) on a clean `v0.2.39`
  worktree; the only drift is the `terminal/setup.py` hunk (+18);
- `--build-arg COMPILE=0` config check is green: patch applied,
  "Building for sm_52 (Maxwell)", `Strata: CUDA enabled, arch 52-real;52-virtual`;
- **the gate-5 failure and its fix were both reproduced**: without it the compile
  stops at `FAILED: CMakeFiles/strata_kernels.dir/src/kernels/cuda/qsa_decode_attn.cu.o`
  with `qsa_attn_sm60.cuh(224|233|267|360|368): error: identifier "__hfma2" is
  undefined`; with it, `ninja -k 0 -C build strata` (keep going, to enumerate
  every other arch-52 break) finishes **exit 0 with no FAILED line and no error**;
- the **whole image builds** with gate 5 in `local/maxwell.patch` (`COMPILE=1`):
  `package_engine.py` emits `0.1.91-linux-x86_64-cuda-cuda12`, `--verify` and the
  library-deps audit accept it ("libraries of
  /opt/strata/components/engine/0.1.91-linux-x86_64-cuda-cuda12/ resolve inside
  this image"), the CPU vision tower builds in the same stage, and the image
  tags as `strata-maxwell:0.2.39`;
- the tag's serve fixes work on the merged tree with the image's own bundled
  Python — 134/134 OK (`test_tool_corpus`, `test_tool_call_envelope`,
  `test_tool_format`, `test_quoted_call_values`, `test_closing_tag_stub`,
  `test_parser_think_end_quotes`, `test_parser_track`, `test_tool_markup_retry`,
  `test_tool_result_names`, `test_think_eos_ban`, `test_reasoning_loop_recovery`),
  157 OK / 1 skipped (`test_admit_order`, `test_admit_retry`,
  `test_parallel_yield`, `test_coalesce_cold_only`, `test_resume_progress`,
  `test_vision_elastic`, `test_vision_tool_image`, `test_has_vision`,
  `test_images`, `test_exif_orientation`, `test_monitor`), and
  `test_server` + `test_responses` + `test_frontend` = 630 with one failure that
  is a **mount artifact, not a code failure**: `VisionTempFiles` needs a writable
  CWD for `Vision.work_dir()`'s space-free fallback, and the read-only mount
  denied it — the same tests are OK against a writable copy (32 OK). Run serve
  tests from a copied, writable `terminal/`, not a `:ro` mount.

Not verified here (same as before): first start and decode on the card, and
the Terminal's engine selection — the last step runs on the P52.

## Verified / not verified at the v0.2.35 sync

Verified 2026-12-19 on the 6-vCPU build VM (no GPU), against the merged
`sync-v0.2.35` tree — not on the card:

- the four hunks apply with `patch -p1 --fuzz=0` and with `git apply --check`
  (whole patch and stage-1 subset) on the merged tree;
- the **whole image builds** (`COMPILE=1`, `STRATA_COMMIT=ee4ec48af`): stage 1
  compiles for 52-real/52-virtual (no ptxas breakage despite 595 commits of new
  NemoChonk sm_70+ kernel code — those targets are never configured, both build
  options default OFF), `package_engine.py` emits
  `0.1.85-linux-x86_64-cuda-cuda12` and `--verify` + the library-deps audit
  accept it; stage 2's `patch -p1` applies; the runtime ELF audit resolves
  every library inside the image;
- in-image audit: `strata --version` → `strata 0.2.35 (build 0.1.85)`,
  `terminal/COMMIT` = `ee4ec48af` (the tree built), `BUILD.json` says
  `archs: "52", vision_reader: cpu`, and the component carries `strata-vision`;
- the tag's serve fixes work on the merged tree with the image's own bundled
  Python: `serve.test_tool_calls_issues_10174_10203` +
  `serve.test_parser_no_closers` → 29/29 OK, and the #10201 `done:` line with
  request id + clock appears in that run.

Not verified here (same as before): first start and decode on the card, and
the Terminal's engine selection — the last step runs on the P52.

## Verified / not verified at the v0.2.34 sync

Verified 2026-12-18 on a 4-core / 8 GB build box (no GPU), against the merged
`sync-v0.2.34` tree — not on the card:

- the four hunks apply with `patch -p1 --fuzz=0` on a clean `v0.2.34` archive
  and with `git apply --check` (both the stage-1 subset and the whole patch);
- `--build-arg COMPILE=0` config check completes in the CUDA 12.9.2 devel image;
- the **whole image builds**: stage 1 compiles all objects for 52-real/52-virtual
  (no ptxas breakage despite the 114 commits of new sm_80+ kernel code),
  `package_engine.py` emits `0.1.84-linux-x86_64-cuda-cuda12` (946 MiB) and
  `--verify` + the library-deps audit accept it; stage 2's `patch -p1` of the
  Terminal applies; the runtime image's ELF audit resolves every library inside
  the image.

Not verified here (same as before): first start and decode on the card, and
the Terminal's engine selection — the last step runs on the P52.

## Regenerate the patch after a sync that moved a hunk

    # edit the five files by hand against the new checkout (see the table above), then:
    git --no-pager diff -- engine/src/core/device.cu engine/src/kernels/cuda/vhead_bitplane.cu \
        terminal/setup.py tools/packaging/package_engine.py engine/src/kernels/cuda/qsa_attn_sm60.cuh \
        > local/maxwell.patch
    git checkout -- engine/src/core/device.cu engine/src/kernels/cuda/vhead_bitplane.cu \
        terminal/setup.py tools/packaging/package_engine.py engine/src/kernels/cuda/qsa_attn_sm60.cuh
    patch -p1 --dry-run --fuzz=0 < local/maxwell.patch     # five "checking file" lines, exit 0

Make **all five** edits before exporting the diff and reset only afterwards:
exporting between edits silently yields a partial patch (happened 2026-12-14 — a
46-line patch that had lost the `vhead_bitplane.cu` hunk).

Do not carry a `.rej`-applied patch forward; a hunk that applies at fuzz 2+
against changed code may be patching the wrong function.

## Verified / not verified

Verified 2026-12-14 on the build box (4 cores / 5 GB, no GPU), against a clean
`v0.2.30` checkout — not on the card:

- the 82-line four-file patch applies with `patch -p1 --fuzz=0` and
  `git apply --check`, no rejected hunks;
- every `COPY` source in `local/Dockerfile` exists in `v0.2.30`;
- the stage-1 subset (`git apply --include='engine/*' --include='tools/*'`)
  applies inside the stage's file set;
- `docker build --target engine-build --build-arg COMPILE=0` completes inside
  `nvidia/cuda:12.9.2-devel-ubuntu24.04`: patch applied, CMake configured
  `arch 52-real;52-virtual`, printed upstream's sm_52 Maxwell warning;
- **the whole stage 1 passes: `--build-arg COMPILE=1` compiles all 150 objects
  (383 s — the sm_52 path compiles far less kernel code than arch 70+ builds, so a
  small GPU-less box is enough), links `strata`, `collect_libs.py` copies 3 CUDA
  libraries, `package_engine.py` builds the component and `--verify` plus
  `binary_deps.py` accept it.** Two real bugs were found only by running this:
  the `vhead_bitplane.cu` double-`atomicAdd` (hunk 2) and the missing RPATH flags.
  Spot-compiling the riskiest objects first (see `sm52_spotcheck.md`) is still the
  cheap first probe, but it did not catch either of those — run the full stage 1
  before the card PC ever sees a build.

Not verified here: first start and decode on the card (the eGPU PC), and the
Terminal's own engine selection. That is the last step on the P52.
