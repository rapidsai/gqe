#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Build libcudf from any cuDF git ref and install it into a prefix that GQE can
# be configured against with -Dcudf_ROOT=<prefix>.
#
# The prefix is self-contained for one cuDF version: besides libcudf, it holds
# the libraries that cuDF builds for itself, such as rmm, and a copy of the
# rapids-cmake that cuDF was built with. GQE's configure uses that copy, so the
# libraries it resolves through rapids-cmake match the ones cuDF expects.
#
# The container image builds its default libcudf with this script, so local
# builds use the same build options as the image.

set -euo pipefail

usage() {
  cat <<'EOF'
Usage: scripts/build_libcudf.sh --ref <ref> --prefix <dir> [options]

Required:
  --ref <ref>        cuDF branch, tag, or full commit SHA (for example main,
                     v26.10.02). It is fetched from the repository's origin.
  --prefix <dir>     Install prefix. Configure GQE with -Dcudf_ROOT=<dir>.

Options:
  --source <dir>     cuDF checkout and build tree (default: <prefix>-src).
                     Reusing it makes later builds incremental.
  --repo <url>       cuDF repository (default: https://github.com/rapidsai/cudf.git).
                     Also replaces the origin of an existing --source checkout.
  --archs <list>     CUDA architectures (default: NATIVE, the GPUs in this machine).
  --jobs <n>         Parallel build jobs (default: nproc).
  --no-ccache        Do not use ccache, even when it is installed.
  -h, --help         Show this help.
EOF
}

ref=""
prefix=""
source_dir=""
repo="https://github.com/rapidsai/cudf.git"
repo_given=false
archs="NATIVE"
jobs="$(nproc)"
use_ccache=true

while [[ $# -gt 0 ]]; do
  case "$1" in
    --ref|--prefix|--source|--repo|--archs|--jobs)
      if [[ $# -lt 2 || "$2" == -* ]]; then
        echo "Missing value for $1" >&2
        usage >&2
        exit 2
      fi
      ;;
  esac
  case "$1" in
    --ref) ref="$2"; shift 2 ;;
    --prefix) prefix="$2"; shift 2 ;;
    --source) source_dir="$2"; shift 2 ;;
    --repo) repo="$2"; repo_given=true; shift 2 ;;
    --archs) archs="$2"; shift 2 ;;
    --jobs) jobs="$2"; shift 2 ;;
    --no-ccache) use_ccache=false; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "${ref}" || -z "${prefix}" ]]; then
  usage >&2
  exit 2
fi
if [[ ! "${jobs}" =~ ^[1-9][0-9]*$ ]]; then
  echo "--jobs must be a positive integer, got '${jobs}'" >&2
  exit 2
fi

prefix="$(realpath -m "${prefix}")"
source_dir="$(realpath -m "${source_dir:-${prefix}-src}")"
build_dir="${source_dir}/cpp/build"

# Check out the requested ref. A blobless clone keeps the first checkout small.
# Later fetches keep that filter on their own; passing --filter again would fail
# for a full clone given with --source. Fetching the ref by name works for
# branches, tags, and full commit SHAs.
#
# An existing checkout is reused only if the directory itself holds .git, which
# is a file in a git worktree. Asking git instead would also accept a directory
# inside another repository, such as a <prefix>-src under the GQE checkout, and
# fetch into that repository.
if [[ ! -e "${source_dir}/.git" ]]; then
  git clone --filter=blob:none --no-checkout "${repo}" "${source_dir}"
elif [[ "${repo_given}" == true ]]; then
  git -C "${source_dir}" remote set-url origin "${repo}"
fi
git -C "${source_dir}" fetch origin "${ref}"
git -C "${source_dir}" checkout --detach FETCH_HEAD
echo "Building libcudf $(git -C "${source_dir}" rev-parse HEAD) (${ref}) into ${prefix}"

cmake_args=(
  -DCUDF_ENABLE_ARROW_S3=OFF
  -DBUILD_BENCHMARKS=OFF
  -DCUDA_ENABLE_LINEINFO=ON
  # Always build rmm from source, even if the environment has its own copy, so
  # that it matches the cuDF version. rapids_logger comes from the conda env:
  # built inside cuDF's build, its static spdlog would be linked into libcudf
  # with all symbols visible, and clash with the spdlog that GQE uses.
  -DCPM_DOWNLOAD_rmm=ON
  # Build the dependencies that cuDF fetches as shared libraries and install
  # them into the prefix. By default cuDF links them statically, which would
  # give libcudf a private copy of rmm: GQE's memory resource settings would
  # then not reach the allocations that libcudf makes.
  -DCUDF_BUILD_STATIC_DEPS=OFF
  # Do not let a rebuild find the libraries that an earlier run installed into
  # the prefix; some of them, such as rtcx, cannot be used from there.
  -DCMAKE_FIND_USE_INSTALL_PREFIX=OFF
)
# Set the launchers either way, so that a rebuild does not keep the value that
# an earlier run cached.
launcher=""
if [[ "${use_ccache}" == true ]] && command -v ccache >/dev/null; then
  launcher=ccache
fi
cmake_args+=(
  "-DCMAKE_C_COMPILER_LAUNCHER=${launcher}"
  "-DCMAKE_CXX_COMPILER_LAUNCHER=${launcher}"
  "-DCMAKE_CUDA_COMPILER_LAUNCHER=${launcher}"
)

# GQE relies on the per-thread default stream (--ptds). build.sh expects the
# --cmake-args value wrapped in literal double quotes.
(
  cd "${source_dir}"
  INSTALL_PREFIX="${prefix}" \
    LIB_BUILD_DIR="${build_dir}" \
    PARALLEL_LEVEL="${jobs}" \
    CUDF_CMAKE_CUDA_ARCHITECTURES="${archs}" \
    ./build.sh libcudf --ptds --cmake-args="\"${cmake_args[*]}\""
)

# Keep the rapids-cmake that cuDF used next to the install, so that GQE's
# configure uses the same one instead of fetching a branch that may have moved.
rapids_cmake_src="${build_dir}/_deps/rapids-cmake-src"
if [[ ! -f "${rapids_cmake_src}/RAPIDS.cmake" ]]; then
  echo "rapids-cmake not found at ${rapids_cmake_src}" >&2
  exit 1
fi
rm -rf "${prefix}/share/gqe/rapids-cmake"
mkdir -p "${prefix}/share/gqe/rapids-cmake"
cp -a "${rapids_cmake_src}/." "${prefix}/share/gqe/rapids-cmake/"
# Record the commit, so that GQE's configure can report which cuDF it uses.
# Uncommitted changes to tracked files survive the checkout above and are built
# in; mark them the way git describe --dirty does.
cudf_commit="$(git -C "${source_dir}" rev-parse HEAD)"
if ! git -C "${source_dir}" diff --quiet HEAD; then
  cudf_commit+="-dirty"
fi
echo "${cudf_commit}" > "${prefix}/share/gqe/cudf-commit"

echo "Installed libcudf into ${prefix}. Configure GQE with -Dcudf_ROOT=${prefix}."
