# Strata, built FROM SOURCE for an NVIDIA Maxwell card (compute capability 5.2, sm_52).
# This is local/Dockerfile on the xelprep/Strata fork: a port of upstream's
# tools/docker/Dockerfile.src at v0.2.41 with the Maxwell deltas marked "# MAXWELL:".
# (v0.2.41 added the $ORIGIN install RUNPATH flags upstream itself — upstream issue #11124,
#  the same gap this port always passed by hand.)
# Compare with upstream on the next sync:  diff -u tools/docker/Dockerfile.src local/Dockerfile
#
# Build (from the repo root, on the PC that will host the card — the image is portable
# across x86-64 hosts with AVX2, so a build on a plain PC works too):
#
#   git pull
#   docker build -t strata-maxwell:0.2.41 -f local/Dockerfile \
#       --build-arg STRATA_COMMIT=$(git rev-parse HEAD) .
#
# Fast sanity check (configures the tree, applies the patch, no compile — a few minutes):
#   docker build -t strata-maxwell:configure-check -f local/Dockerfile --target engine-build \
#       --build-arg COMPILE=0 .
#
# The build reads its ignore list from local/Dockerfile.dockerignore (Docker's rule: an ignore
# file named after the -f file). Without it the build context carries .git and the whole repo.
#
# CUDA 13 is NOT usable here (it dropped sm_52/sm_60/sm_70 codegen), hence the 12.9 toolkit.
# Upstream's own CUDA 12 line (GTX 10 / P100 / V100) is:
#   --build-arg CUDA_IMAGE=nvidia/cuda:12.9.2-devel-ubuntu24.04 --build-arg CUDA_ARCHITECTURES="60;61;70;75"
# The Maxwell line below differs by arch 52 plus maxwell.patch (see local/README.md).
#
# Run: host needs an NVIDIA driver >= 575.51 (CUDA 12 engines) and the NVIDIA Container Toolkit.
#   docker run --rm --gpus all -p 127.0.0.1:8080:8080 --ulimit memlock=-1 --shm-size 2g --stop-timeout 120 \
#            -v strata-data:/data -e MODEL=IQ3_S -e FAMILY=qwen -e CONTEXT=262144 -e API_KEY=*** strata-maxwell:0.2.41

ARG CUDA_IMAGE=nvidia/cuda:12.9.2-devel-ubuntu24.04
ARG RUNTIME_BASE=ubuntu:24.04

# ---- 1. compile the engine and make its component package
FROM ${CUDA_IMAGE} AS engine-build
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PATH=/venv/bin:$PATH
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates git libgomp1 libatomic1 python3 python3-pip python3-venv unzip \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
# MAXWELL: upstream uses one `COPY . .`; this stage lists the folders the engine build reads
# (engine sources, packaging scripts, the two requirements files, the strata_control module that
# package_engine.py imports, the fixture engine/CMake references, and the patch itself). Keeping
# them explicit — and keeping the terminal/strata_control COPY after the compile RUN where the
# tree allows — means an edit to local/Dockerfile, local/README.md or the Terminal stage does not
# re-hash the compiled sm_52 engine layers. Anything upstream's engine configure reads outside
# engine/ has to be listed here; the configure-only check above fails loudly if a path is missing.
COPY engine/ engine/
COPY tools/ tools/
COPY notices/ notices/
COPY terminal/requirements.txt terminal/requirements-build.txt terminal/
COPY terminal/tools/iq_fixture.py terminal/tools/
# MAXWELL VISION: the CPU picture reader builds in stage 1, so its sources join the COPY list.
COPY terminal/tools/vision/ terminal/tools/vision/
COPY local/maxwell.patch local/maxwell.patch

# MAXWELL: the local changes upstream still lacks (local/README.md lists them and the regenerate
# recipe). Only the two engine-side files exist in this stage's file set, so the hunk for
# terminal/setup.py (applied in stage 2) is filtered out with `git apply --include` — a plain
# `patch -p1 < local/maxwell.patch` here dies on the hunk whose file is not in the stage, and
# this patch build has no `--exclude`. --check first: a clear "upstream moved this hunk" message
# instead of a partial apply.
RUN git apply --check --include='engine/*' --include='tools/*' local/maxwell.patch \
 && git apply --include='engine/*' --include='tools/*' local/maxwell.patch

# MAXWELL: arch 52 for a Maxwell card; upstream's own loop turns -DSTRATA_EXPERIMENTAL_SM60=ON on
# by itself for any arch below 75 (engine/cmake/backends/cuda.cmake), and CMake prints its
# "Building for sm_52 (Maxwell)" warning, which is what we want to see in this build.
ARG CUDA_ARCHITECTURES=52
# MAXWELL: the extra shape runners (strata-hy4, strata-inkling, strata-ling32) are built for
# newer architectures upstream validates; a Maxwell build leaves them out. Their CMake scripts
# also read tool sources and tensor-core paths that are not sm_52 targets.
# MAXWELL VISION: the picture reader IS built, but as the CPU tower (STRATA_VISION_CUDA stays
# OFF). Upstream's Dockerfile.src configures the CUDA variant, whose sources carry tensor-core
# paths; the default tower is portable AVX2 C++ with runtime kernel dispatch and compiles clean
# on this base (17/17 targets on 12.9.2-devel-ubuntu24.04, links only libstdc++/libm/libgcc/libc).
# Upstream runs the CPU reader on any card below 24 GB anyway — the 12 GB Titan X is that case.
ARG BUILD_VISION=1
ARG BUILD_HY4=0
ARG BUILD_INKLING=0
ARG BUILD_LING32=0
# MAXWELL: COMPILE=0 stops after configure (the tree + patch + flags check above) without compiling.
ARG COMPILE=1
ARG ENGINE_VERSION=
RUN python3 -m venv /venv && /venv/bin/pip install --no-cache-dir -r terminal/requirements.txt -r terminal/requirements-build.txt
# ggml comes from the vendored engine/third_party/strata-ggml; strata-vision is Strata's own reader
# (terminal/tools/vision/own): nothing is downloaded.
# MAXWELL: the three CMAKE_*RPATH flags are not in upstream's Dockerfile.src but are what its own
# packaging scripts pass (tools/packaging/build_cuda_linux.sh:40, build_split_cuda.sh:23) and what
# tools/packaging/elf_check.py requires: without them the linked engine carries a RUNPATH into the
# build container's CUDA folder and package_engine.py refuses the package ("looks for libraries in a
# folder of the build machine"). $ORIGIN makes the package find the CUDA libraries it bundles beside it.
RUN set -e; \
    real=""; for a in $(echo "$CUDA_ARCHITECTURES" | tr ';,' '  '); do real="$real;${a}-real"; done; real=${real#;}; \
    last=$(echo "$CUDA_ARCHITECTURES" | tr ';,' '  ' | awk '{print $NF}'); \
    sm60=OFF; for a in $(echo "$CUDA_ARCHITECTURES" | tr ';,' '  '); do if [ "$a" -lt 75 ]; then sm60=ON; fi; done; \
    hy4=OFF; [ "$BUILD_HY4" = "1" ] && hy4=ON || true; \
    ink=OFF; [ "$BUILD_INKLING" = "1" ] && ink=ON || true; \
    ling=OFF; lingarch=""; if [ "$BUILD_LING32" = "1" ]; then ling=ON; for a in $(echo "$CUDA_ARCHITECTURES" | tr ';,' '  '); do if [ "$a" -ge 75 ]; then lingarch="$lingarch;${a}-real"; fi; done; lingarch="${lingarch#;};$last-virtual"; fi; \
    /venv/bin/cmake -G Ninja -S engine -B build -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF \
        -DSTRATA_EXPERIMENTAL_SM60=$sm60 -DSTRATA_BUILD_HY4=$hy4 -DSTRATA_BUILD_INKLING=$ink -DSTRATA_BUILD_LING32=$ling -DLING32_CUDA=$ling "-DLING32_CUDA_ARCH=${lingarch:-86}" \
        -DSTRATA_BUILD_HY4_FLASH=OFF \
        -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON -DSTRATA_Q6K_EXPERTS=ON \
        -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_SKIP_BUILD_RPATH=OFF '-DCMAKE_INSTALL_RPATH=$ORIGIN' \
        "-DCMAKE_CUDA_ARCHITECTURES=${real};${last}-virtual"
RUN set -e; [ "$COMPILE" = "1" ] || { echo "COMPILE=0: configure only, stopping here"; exit 0; }; \
    . tools/packaging/engine_targets.sh; targets=$(engine_targets /venv/bin/cmake build); \
    [ "$BUILD_HY4" = "1" ] && targets="$targets strata-hy4" || true; \
    [ "$BUILD_INKLING" = "1" ] && targets="$targets strata-inkling" || true; \
    [ "$BUILD_LING32" = "1" ] && targets="$targets strata-ling32" || true; \
    /venv/bin/cmake --build build --target $targets -j "$(nproc)"; \
    if [ "$BUILD_VISION" = "1" ]; then \
      /venv/bin/cmake -G Ninja -S terminal/tools/vision -B build-vision -DCMAKE_BUILD_TYPE=Release \
          -DSTRATA_PORTABLE=ON; \
      /venv/bin/cmake --build build-vision --target strata-vision -j "$(nproc)"; \
    fi

# MAXWELL: after the COMPILE layer, so a strata_control or Terminal edit cannot throw the compiled
# engine out of the cache — but before the packaging layer, because package_engine.py imports
# strata_control (terminal/strata_control/shape_engine.py) and lib_notices reads tools/packaging/notices/.
COPY terminal/strata_control/ terminal/strata_control/

# MAXWELL: skipped entirely when COMPILE=0 (no binaries to stage or verify).
# MAXWELL VISION: --allow-stale-vision is deliberate. package_engine's guard wants BUILD.json
# vision_archs to cover the package's sm_NN so a GPU-compiled reader can never hit "device
# kernel image is invalid" on a card it was not built for; our reader is the CPU tower and
# carries no GPU code at all, so there is no kernel to go stale. Upstream CUDA packages
# always stamp vision_archs; ours says "vision_reader": "cpu" instead.
RUN set -e; [ "$COMPILE" = "1" ] || exit 0; \
    mkdir -p /stage /engine /shapes; \
    cp build/strata /stage/; \
    [ -f build/libstrata_kq.so ] && cp build/libstrata_kq.so /stage/ || true; \
    [ -f build-vision/bin/strata-vision ] && cp build-vision/bin/strata-vision /stage/ || true; \
    ver="${ENGINE_VERSION:-$(sed -n 's/^[[:space:]]*project([^)]*VERSION[[:space:]]*\([0-9][0-9.]*\).*/\1/p' engine/CMakeLists.txt | head -1)}"; \
    cudafull=$(nvcc --version | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -1); cudamajor=${cudafull%%.*}; \
    if [ "$cudamajor" = 13 ]; then mindriver=580.65; else mindriver=575.51; fi; \
    vision_note=""; [ -f /stage/strata-vision ] && vision_note=", \"vision_reader\": \"cpu\""; \
    echo "{\"version\": \"$ver\", \"source\": \"docker build (maxwell port)\", \"archs\": \"$CUDA_ARCHITECTURES\", \"cuda\": \"$cudamajor\", \"portable\": true${vision_note}}" > /stage/BUILD.json; \
    python3 tools/packaging/collect_libs.py --binary build/strata --search /usr/local/cuda/lib64 --out /stage --also 'libcublasLt.so*'; \
    archs=""; for a in $(echo "$CUDA_ARCHITECTURES" | tr ';,' '  '); do archs="$archs --arch sm_$a"; done; \
    last=$(echo "$CUDA_ARCHITECTURES" | tr ';,' '  ' | awk '{print $NF}'); \
    python3 tools/packaging/package_engine.py --src /stage --backend cuda --version "$ver" --out /engine $archs --arch "compute_$last" \
        --min-driver nvidia=$mindriver --variant cuda$cudamajor --platform linux-x86_64 --build-id "docker-source-maxwell-${ver}-cuda${cudafull}" --include SYSTEM-LIBS.txt --include 'libstrata_kq*' \
        --include strata-vision --include 'licenses/*' --allow-stale-vision; \
    for d in /engine/*/; do python3 tools/packaging/package_engine.py --verify "$d"; python3 tools/packaging/binary_deps.py "$d"; done

# MAXWELL: after the compile layers, so a strata_control or Terminal edit cannot throw the
# compiled engine out of the cache. package_engine.py imports strata_control from terminal/.
COPY terminal/strata_control/ terminal/strata_control/

# ---- 2. the Terminal (the release archive, built here)
FROM ${RUNTIME_BASE} AS terminal
ARG STRATA_COMMIT=
ENV STRATA_BUILD_COMMIT=${STRATA_COMMIT}
ENV DEBIAN_FRONTEND=noninteractive
# MAXWELL: + patch (the patch is applied inside /src below).
RUN apt-get update && apt-get install -y --no-install-recommends python3 ca-certificates git patch && rm -rf /var/lib/apt/lists/*
COPY . /src/
# MAXWELL: the same patch, so the Terminal's bundled setup.py admits Maxwell cards (sm60_card covers
# 52): without it the launch path calls the card "not supported" and the packaged sm_52 engine never
# starts. The other two hunks re-apply harmlessly here (their files are in the same context).
RUN cd /src && patch -p1 --dry-run < local/maxwell.patch && patch -p1 < local/maxwell.patch
RUN python3 /src/tools/packaging/package_terminal.py --out /out --cache /cache \
 && mkdir -p /opt/strata \
 && tar -xzf /out/strata-terminal-*-linux-x86_64.tar.gz -C /opt/strata \
 && mv /opt/strata/strata-terminal-* /opt/strata/terminal \
 && /opt/strata/terminal/bin/strata --version
# gguf-py (the model preparation tools) is part of the Terminal archive (engine/third_party/strata-gguf-py),
# so the first start fetches nothing from GitHub and the image needs no llama.cpp: check that it is there
RUN test -f /opt/strata/terminal/third_party/strata-gguf-py/gguf/__init__.py

# ---- 3. the runtime image (same as tools/docker/Dockerfile's, FLAVOR=cuda)
FROM ${RUNTIME_BASE}
ARG STRATA_VERSION=dev
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends tini ca-certificates libgomp1 libatomic1 libnuma1 zlib1g \
    && rm -rf /var/lib/apt/lists/* /var/cache/apt/*
COPY --from=terminal /opt/strata/terminal /opt/strata/terminal
COPY --from=engine-build /engine/ /opt/strata/components/engine/
COPY --from=engine-build /shapes/ /opt/strata/components/shapes/
COPY tools/docker/entrypoint.sh tools/docker/healthcheck.sh /opt/strata/
COPY tools/docker/strata-wrapper.sh /usr/local/bin/strata
RUN chmod 0755 /opt/strata/entrypoint.sh /opt/strata/healthcheck.sh /usr/local/bin/strata
RUN set -e; \
    for d in /opt/strata/components/engine/*/ /opt/strata/components/shapes/*/engine/*/; do \
      [ -d "$d" ] || continue; \
      miss=$(find "$d" -type f \( -name 'strata*' -o -name '*.so' -o -name '*.so.*' \) ! -name '*.json' ! -name '*.txt' | while read -r f; do \
               head -c4 "$f" | grep -q ELF || continue; \
               LD_LIBRARY_PATH="$d" ldd "$f" 2>/dev/null | grep 'not found' | grep -v -E 'libcuda\.so|libnvidia|libnvcuvid' | sed "s|^|$(basename "$f"): |"; \
             done | sort -u); \
      if [ -n "$miss" ]; then echo "MISSING LIBRARIES in $d"; echo "$miss"; exit 1; fi; \
      echo "libraries of $d resolve inside this image"; \
    done
ENV STRATA_COMPONENTS_DIR=/opt/strata/components STRATA_INSTALL_DIR=/data/install XDG_STATE_HOME=/data/state \
    XDG_CONFIG_HOME=/data/config HOME=/data/home PORT=8080 LANG=C.UTF-8 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 STRATA_IN_DOCKER=1 \
    NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility
VOLUME ["/data"]
EXPOSE 8080
LABEL org.opencontainers.image.title="Strata" com.strata.flavor="cuda12" com.strata.build="from-source" com.strata.maxwell="yes" org.opencontainers.image.version="${STRATA_VERSION}"
HEALTHCHECK --interval=30s --timeout=8s --start-period=2h --retries=3 CMD ["/opt/strata/healthcheck.sh"]
STOPSIGNAL SIGTERM
ENTRYPOINT ["/usr/bin/tini", "--", "/opt/strata/entrypoint.sh"]
CMD ["run"]
