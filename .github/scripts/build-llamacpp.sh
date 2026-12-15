#!/usr/bin/env bash
# Build llama.cpp's server for Tomecast's AI add-ons (the LFM3 cleanup pass and MiniCPM-OCR) on
# an old base system, so it runs on nearly every Linux distro from 2019 on. Upstream's own Linux
# x64 binaries are built on Ubuntu 22.04: they need glibc 2.34, the system's libstdc++ from
# GCC 12 or newer, and the system's libgomp and OpenSSL 3, so they don't start on RHEL, Alma or
# Rocky 8 and 9, or on many other systems.
#
# Runs inside the manylinux_2_28 image (AlmaLinux 8: glibc 2.28, gcc-toolset-14), which
# .github/workflows/llamacpp-build.yml pins by digest:
#
#   build-llamacpp.sh VARIANT SOURCE OUTPUT
#
#   VARIANT  cpu or vulkan
#   SOURCE   a clean checkout of https://github.com/ggml-org/llama.cpp at $LLAMACPP_COMMIT
#   OUTPUT   an empty folder for the bundle: llama-server, llama-quantize, the libraries they
#            load, LICENSE, licenses/ and BUILD-INFO.txt, all at the top level
#
# The source is upstream's, unchanged, built with upstream's release options for its Linux
# x64 builds (.github/workflows/release.yml at that commit), with these differences:
#   - it's built against glibc 2.28 instead of 2.35;
#   - it uses the system's libstdc++ as old as GCC 8's (GLIBCXX_3.4.25): the toolset links
#     what's newer into each file, the manylinux way;
#   - the OpenMP runtime (libgomp.so.1, from the base system's GCC 8) is in the bundle;
#   - only llama-server and llama-quantize are built: no RPC backend, no llama-connect,
#     no web UI, and no HTTPS (Tomecast downloads models itself, so the server never does).
# Like upstream's, the CPU backend is built once per x86-64 CPU generation, and the server
# loads the best one the CPU supports when it starts (GGML_CPU_ALL_VARIANTS).
#
# Optional environment: CCACHE_DIR (use ccache), VULKAN_TOOLS (where to keep what
# build-vulkan-tools.sh builds, so CI can cache it), BUILD_URL (for BUILD-INFO.txt).
set -euo pipefail
trap 'echo "build-llamacpp.sh: line $LINENO failed: $BASH_COMMAND" >&2' ERR

variant=${1:?usage: build-llamacpp.sh cpu|vulkan SOURCE OUTPUT}
src=$(realpath "${2:?missing SOURCE}")
out=${3:?missing OUTPUT}
: "${LLAMACPP_VERSION:?set LLAMACPP_VERSION, e.g. 1.1.1}"
: "${LLAMACPP_COMMIT:?set LLAMACPP_COMMIT to the full commit SHA of that release}"
: "${LLAMACPP_BUILD_NUMBER:?set LLAMACPP_BUILD_NUMBER to the upstream build number of that commit, e.g. 12977}"
case "$variant" in cpu | vulkan) ;; *) echo "unknown variant: $variant" >&2 && exit 2 ;; esac
jobs=$(nproc)
work=$(mktemp -d)
programs=(llama-server llama-quantize)
# The image's Pythons live in /opt/python; some build steps need a python3 on PATH.
command -v python3 >/dev/null || export PATH="/opt/python/cp312-cp312/bin:$PATH"

log() { printf '\n=== %s\n' "$*"; }

# --- Check the source ---------------------------------------------------------------------
git config --global --add safe.directory "$src"
actual=$(git -C "$src" rev-parse HEAD)
if [ "$actual" != "$LLAMACPP_COMMIT" ]; then
    echo "expected llama.cpp at $LLAMACPP_COMMIT, found $actual" >&2
    exit 1
fi
if [ -n "$(git -C "$src" status --porcelain)" ]; then
    echo "the llama.cpp checkout has local changes; refusing to build" >&2
    exit 1
fi

# --- Build options ------------------------------------------------------------------------
# Unlike audio.cpp's single program, llama.cpp is a set of libraries that pass C++ objects to
# each other, so they must share one libstdc++: a private copy in each (-static-libstdc++)
# crashed on exit ("free(): invalid pointer"). They use the system's libstdc++.so.6, which
# every desktop distro has (the graphics drivers and Tomecast's window need it too), and
# gcc-toolset links the parts newer than GCC 8's into each file, so GLIBCXX_3.4.25 is enough.
# OpenMP can't be linked in statically (libgomp.a's thread-local storage only works in a
# program, not in a library), and many systems don't have libgomp, so the bundle carries the
# base system's libgomp.so.1.
cmake_args=(
    -DCMAKE_BUILD_TYPE=Release
    # The build number and commit upstream's own build of this commit reports in --version
    # (the checkout is shallow, so git can't count them).
    -DLLAMA_BUILD_NUMBER="$LLAMACPP_BUILD_NUMBER"
    -DLLAMA_BUILD_COMMIT="${LLAMACPP_COMMIT:0:9}"
    -DLLAMA_BUILD_IS_DEV=OFF
    # Upstream's release options for its Linux x64 builds.
    -DBUILD_SHARED_LIBS=ON
    -DGGML_BACKEND_DL=ON
    -DGGML_NATIVE=OFF
    -DGGML_CPU_ALL_VARIANTS=ON
    "-DCMAKE_INSTALL_RPATH=\$ORIGIN"
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON
    -DLLAMA_BUILD_TOOLS=ON
    -DLLAMA_BUILD_SERVER=ON
    -DLLAMA_BUILD_EXAMPLES=OFF
    -DLLAMA_BUILD_TESTS=OFF
    # Left out: what Tomecast doesn't use, or what would fetch things during the build.
    -DGGML_RPC=OFF
    -DLLAMA_CONNECT=OFF
    -DLLAMA_BUILD_APP=OFF
    -DLLAMA_BUILD_UI=OFF
    -DLLAMA_USE_PREBUILT_UI=OFF
    -DLLAMA_OPENSSL=OFF
    -DGGML_CCACHE=OFF
)
run=()
if [ "$variant" = vulkan ]; then
    # Vulkan headers, a loader to link against, and glslc, built from pinned sources.
    tools=${VULKAN_TOOLS:-$work/vulkan-tools}
    tools_script="$(dirname "$(realpath "$0")")/build-vulkan-tools.sh"
    if [ "$(cat "$tools/.built-by" 2>/dev/null)" != "$(sha256sum "$tools_script" | cut -d' ' -f1)" ]; then
        log "Building the Vulkan headers, loader and glslc into $tools"
        "$tools_script" "$tools"
    else
        log "Using the Vulkan tools already built in $tools"
    fi
    export VULKAN_SDK=$tools
    export PATH="$tools/bin:$PATH"
    # ggml-vulkan asks CMake for SPIR-V Headers' package; build-vulkan-tools.sh installs only
    # the headers themselves, so describe them here.
    spirv_cmake="$work/spirv-headers-cmake"
    mkdir -p "$spirv_cmake"
    cat >"$spirv_cmake/SPIRV-HeadersConfig.cmake" <<EOF
if(NOT TARGET SPIRV-Headers::SPIRV-Headers)
    add_library(SPIRV-Headers::SPIRV-Headers INTERFACE IMPORTED)
    set_target_properties(SPIRV-Headers::SPIRV-Headers PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "$tools/include")
endif()
EOF
    cmake_args+=(-DGGML_VULKAN=ON "-DSPIRV-Headers_DIR=$spirv_cmake")
    # The bundle uses the system's Vulkan loader; here, point it at the build-time one.
    run=(env "LD_LIBRARY_PATH=$tools/lib")
fi
if [ -n "${CCACHE_DIR:-}" ]; then
    if ! command -v ccache >/dev/null; then
        dnf install -y -q ccache
    fi
    cmake_args+=(-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache)
    ccache --zero-stats >/dev/null
fi

# --- Build --------------------------------------------------------------------------------
build="$work/build"
log "Configuring llama.cpp $LLAMACPP_VERSION ($variant)"
if ! cmake -S "$src" -B "$build" "${cmake_args[@]}"; then
    tail -n 150 "$build/CMakeFiles/CMakeConfigureLog.yaml" >&2 || true
    exit 1
fi
# Without OpenMP, ggml quietly falls back to its own thread pool; upstream's builds use OpenMP.
if ! grep -q '^GGML_OPENMP_ENABLED:INTERNAL=ON$' "$build/CMakeCache.txt"; then
    echo "CMake didn't find OpenMP (is the libgomp package installed?)" >&2
    exit 1
fi
# The backends (every CPU variant, and Vulkan) are built as dependencies of the ggml library.
log "Building ${programs[*]} with $jobs jobs"
cmake --build "$build" --parallel "$jobs" --target "${programs[@]}"
[ -n "${CCACHE_DIR:-}" ] && ccache --show-stats

# --- Bundle -------------------------------------------------------------------------------
# The programs, the backends ggml loads at run time (libggml-<backend>*.so, found next to the
# program), and every library those need, by the name they ask for (no symlinks).
log "Bundling into $out"
bin="$build/bin"
mkdir -p "$out"
for p in "${programs[@]}"; do install -m 0755 "$bin/$p" "$out/$p"; done
mapfile -t backends < <(cd "$bin" && find . -maxdepth 1 -type f -name 'libggml-*.so' \
    ! -name 'libggml-base.so*' -printf '%f\n' | LC_ALL=C sort)
if [ "$variant" = vulkan ] && [[ " ${backends[*]} " != *" libggml-vulkan.so "* ]]; then
    echo "the Vulkan backend wasn't built" >&2
    exit 1
fi
for b in "${backends[@]}"; do install -m 0755 "$bin/$b" "$out/$b"; done
# Libraries every desktop system has (glibc's, and GCC's C++ runtime), plus the Vulkan loader,
# which the Vulkan backend needs and is installed with any graphics driver.
system=" libc.so.6 libm.so.6 libdl.so.2 libpthread.so.0 librt.so.1 ld-linux-x86-64.so.2 libgcc_s.so.1 libstdc++.so.6 "
[ "$variant" = vulkan ] && system+="libvulkan.so.1 "
from_base=" libgomp.so.1 " # copied from the base system
needed_by() { readelf -d "$1" | sed -n 's/.*Shared library: \[\(.*\)\]/\1/p'; }
added=1
while [ "$added" -gt 0 ]; do
    added=0
    for f in "$out"/*; do
        [ -f "$f" ] || continue
        while read -r lib; do
            [ -n "$lib" ] && [ ! -e "$out/$lib" ] || continue
            if [[ "$system" == *" $lib "* ]]; then
                continue
            elif [ -e "$bin/$lib" ]; then
                cp -L "$bin/$lib" "$out/$lib"
            elif [[ "$from_base" == *" $lib "* ]]; then
                path=$(ldconfig -p | awk -v n="$lib" '$1 == n && /x86-64/ && !p {print $NF; p = 1}')
                cp -L "${path:?$lib is not installed on the build system}" "$out/$lib"
            else
                echo "$(basename "$f") needs $lib, which isn't on every system" >&2
                exit 1
            fi
            chmod 0755 "$out/$lib"
            added=$((added + 1))
        done < <(needed_by "$f")
    done
done
for f in "$out"/*; do strip --strip-debug "$f"; done

# Licenses: llama.cpp's own (MIT, which covers ggml), and those of the code compiled in.
install -m 0644 "$src/LICENSE" "$out/LICENSE"
mkdir -p "$out/licenses"
(cd "$src" && find vendor licenses -type f \
    \( -iname 'licen[cs]e*' -o -iname 'copying*' -o -iname 'notice*' \) \
    -exec cp --parents {} "$out/licenses/" \;)
# The CPU backend's llamafile matrix code carries its own MIT notice in its header.
sed -n '1,/^$/p' "$src/ggml/src/ggml-cpu/llamafile/sgemm.cpp" >"$out/licenses/llamafile-sgemm.txt"
mkdir -p "$out/licenses/gcc-runtime"
cp /usr/share/licenses/libgcc/COPYING3 /usr/share/licenses/libgcc/COPYING.RUNTIME \
    "$out/licenses/gcc-runtime/"
if [ "$variant" = vulkan ]; then
    cp -r "$tools/licenses/." "$out/licenses/"
fi
cat >"$out/licenses/README.txt" <<'EOF'
Licenses of the third-party code compiled into these programs and libraries, copied from the
llama.cpp source tree (vendor/ and licenses/) and, for the Vulkan build, from the Vulkan and
SPIR-V headers. ggml is part of llama.cpp, under its MIT license in LICENSE.

These come with their license text inside the source file rather than in a separate file:
stb_image (public domain or MIT), miniaudio (public domain or MIT-0), sheredom's
subprocess.h (the Unlicense, public domain) and SHA-1 by Steve Reid (public domain).
llamafile-sgemm.txt is the MIT notice of the CPU backend's llamafile matrix code.

The GCC runtime: the parts of libstdc++ newer than GCC 8's are linked into each file (the rest
comes from the system's libstdc++.so.6), and libgomp.so.1 (OpenMP, from the base system's
GCC 8) is included as a file. Both are under the GPL version 3 with the GCC Runtime Library
Exception (gcc-runtime/), which allows this.
EOF

# A server that doesn't start fails the build here.
for args in --version --list-devices; do
    if ! output=$("${run[@]}" "$out/llama-server" "$args" 2>&1); then
        echo "llama-server $args failed:" >&2
        echo "$output" >&2
        "${run[@]}" ldd "$out/llama-server" >&2 || true
        exit 1
    fi
    [ "$args" = --version ] && version=$output || devices=$output
done
cat >"$out/BUILD-INFO.txt" <<EOF
llama.cpp $LLAMACPP_VERSION ($variant), built for Tomecast.

Source:   https://github.com/ggml-org/llama.cpp at commit $LLAMACPP_COMMIT
          (tag v$LLAMACPP_VERSION, upstream build b$LLAMACPP_BUILD_NUMBER), unchanged
Programs: ${programs[*]}
Built by: ${BUILD_URL:-a local run of .github/scripts/build-llamacpp.sh}
Base:     $(grep -oP "(?<=^PRETTY_NAME=\").*(?=\")" /etc/os-release), $(ldd --version | head -n1)
Compiler: $(gcc --version | head -n1)
OpenMP:   libgomp.so.1 from $(rpm -q libgomp)
Options:  ${cmake_args[*]}

$version
EOF
cat "$out/BUILD-INFO.txt"
echo "$devices"

# --- Check that it really is portable ------------------------------------------------------
log "Checking the bundle"
mapfile -t elves < <(cd "$out" && find . -maxdepth 1 -type f ! -name '*.txt' ! -name LICENSE \
    -printf '%f\n' | LC_ALL=C sort)
newest=GLIBC_2.0
for f in "${elves[@]}"; do
    path="$out/$f"
    # Each library it needs is in the bundle or on every system (checked while bundling), and
    # each symbol it needs is found (ldd -r), including OpenMP's in the older libgomp.
    unresolved=$("${run[@]}" ldd -r "$path" 2>&1 | grep -E 'not found|undefined symbol' || true)
    if [ -n "$unresolved" ]; then
        echo "$f has unresolved libraries or symbols:" >&2
        echo "$unresolved" >&2
        exit 1
    fi
    # The libraries are found next to the program, and nowhere else.
    if [ "$f" != libgomp.so.1 ]; then
        paths=$(readelf -d "$path" | sed -n 's/.*R\(UN\)\{0,1\}PATH).*\[\(.*\)\]/\2/p')
        # shellcheck disable=SC2016 # a literal $ORIGIN
        if [ "$paths" != '$ORIGIN' ]; then
            echo "$f has the library search path \"$paths\"; it should be \$ORIGIN" >&2
            exit 1
        fi
    fi
    glibc=$(objdump -T "$path" | { grep -oE 'GLIBC_[0-9]+\.[0-9]+(\.[0-9]+)?' || true; } | sort -uV | tail -n1)
    newest=$(printf '%s\n' "$newest" "${glibc:-GLIBC_2.0}" | sort -V | tail -n1)
    # No newer libstdc++ than GCC 8's (AlmaLinux 8), and no copy of libstdc++ inside.
    for v in GLIBCXX_3.4.25 CXXABI_1.3.11; do
        need=$(objdump -T "$path" | { grep -oE "\(${v%_*}_[0-9.]+\)" || true; } | tr -d '()' | sort -uV | tail -n1)
        if [ -n "$need" ] && [ "$(printf '%s\n' "$need" "$v" | sort -V | tail -n1)" != "$v" ]; then
            echo "$f needs $need, newer than GCC 8's libstdc++ ($v)" >&2
            exit 1
        fi
    done
    if nm -D --defined-only "$path" | grep -qwE '__cxa_throw|__gxx_personality_v0|_ZSt9terminatev'; then
        echo "$f has its own copy of libstdc++; it should use the system's" >&2
        exit 1
    fi
done
echo "Newest glibc symbol version needed: $newest"
if [ "$(printf '%s\n' "$newest" GLIBC_2.28 | sort -V | tail -n1)" != GLIBC_2.28 ]; then
    echo "the bundle needs $newest, newer than this base system's 2.28" >&2
    exit 1
fi
if ! printf '%s\n' "${elves[@]}" | grep -q '^libggml-cpu-haswell\.so$'; then
    echo "the AVX2 (haswell) CPU backend is missing" >&2
    exit 1
fi
rm -rf "$work"
log "Done: ${#elves[@]} files, $(du -sh "$out" | cut -f1), needs $newest"
