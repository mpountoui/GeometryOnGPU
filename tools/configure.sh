#!/usr/bin/env bash
# Configures a CMake build directory with the right host compiler and CUDA architecture for this machine.
#
#   tools/configure.sh [build-dir] [extra cmake arguments...]      (default build-dir: build)
#
# - Host compiler: tests and benchmarks need <print>, so GCC >= 14 on Linux (g++-15, g++-14, or g++ if it
#   is new enough); on macOS the default Apple clang. Stops with the install command if there is none.
# - A build directory configured with a different compiler is deleted first: CMake caches the compiler.
# - CUDA: a GPU that this nvcc does not know (sm_103 with nvcc < 12.9) gets CMAKE_CUDA_ARCHITECTURES=100,
#   whose code runs on it. Otherwise CMake's default (native) is kept.
set -euo pipefail
cd "$(dirname "$0")/.."

dir=build
if [[ $# -gt 0 && $1 != -* ]]; then
	dir=$1
	shift
fi

# Prints the C++ compiler to use, or nothing.
find_compiler() {
	if [[ $(uname) == Darwin ]]; then
		command -v c++
		return
	fi
	for candidate in g++-15 g++-14 g++; do
		if command -v "$candidate" > /dev/null && (( $("$candidate" -dumpversion | cut -d. -f1) >= 14 )); then
			command -v "$candidate"
			return
		fi
	done
}

# Prints a -DCMAKE_CUDA_ARCHITECTURES argument when the default (native) would not work, else nothing.
cuda_architecture_argument() {
	if ! command -v nvidia-smi > /dev/null || ! command -v nvcc > /dev/null; then
		return
	fi
	local capability nvcc_version
	capability=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d ' ')
	nvcc_version=$(nvcc --version | sed -n 's/.*release \([0-9.]*\).*/\1/p')
	if [[ $capability == 10.3 && $(printf '%s\n' "$nvcc_version" 12.9 | sort -V | head -n 1) != 12.9 ]]; then
		echo "-DCMAKE_CUDA_ARCHITECTURES=100"
	fi
}

compiler=$(find_compiler || true)
if [[ -z $compiler ]]; then
	echo "No GCC >= 14 found (needed for <print>). On Ubuntu: sudo apt-get install g++-14" >&2
	exit 1
fi

cache="$dir/CMakeCache.txt"
if [[ -f $cache ]]; then
	cached=$(sed -n 's/^CMAKE_CXX_COMPILER:[A-Z]*=//p' "$cache")
	if [[ -n $cached && $(realpath "$cached") != $(realpath "$compiler") ]]; then
		echo "$dir was configured with $cached; deleting it to configure with $compiler"
		rm -rf "$dir"
	fi
fi

arguments=(-S . -B "$dir" -DCMAKE_CXX_COMPILER="$compiler")
architecture=$(cuda_architecture_argument)
if [[ -n $architecture && " $* " != *CMAKE_CUDA_ARCHITECTURES* ]]; then
	echo "This nvcc does not know the GPU's architecture: adding $architecture"
	arguments+=("$architecture")
fi
echo "cmake ${arguments[*]} $*"
cmake "${arguments[@]}" "$@"
