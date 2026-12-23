#!/usr/bin/env bash
# Print the machine, the compilers and the OpenMP runtimes used for the measurements.
# Usage: bash scripts/sysinfo.sh
# It runs on Linux. It does not print the computer name or the user name, unless an OpenMP
# variable of the environment contains them, for example in a path.
set -euo pipefail
export LC_ALL=C

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
# The smallest program that starts an OpenMP runtime.
printf 'int main() {\n#pragma omp parallel\n    {}\n}\n' > "$tmp/empty.cpp"

echo "== System"
sed -n 's/^PRETTY_NAME="\(.*\)"$/\1/p' /etc/os-release
uname -srm

echo
echo "== CPU"
lscpu | grep -E -e '^(Model name|CPU\(s\)|Thread\(s\) per core|Core\(s\) per socket):' \
    -e '^(Socket\(s\)|NUMA node\(s\)|Hypervisor vendor):'
echo "SIMD flags: $(grep -m1 '^flags' /proc/cpuinfo | tr ' ' '\n' |
    grep -xE 'sse4_2|avx|avx2|fma|avx512f' | paste -sd ' ')"
echo "Frequency governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor \
    2> /dev/null || echo "not exposed")"

echo
echo "== Caches of CPU 0"
for index in /sys/devices/system/cpu/cpu0/cache/index*; do
    echo "L$(cat "$index/level") $(cat "$index/type"): $(cat "$index/size")," \
        "$(cat "$index/ways_of_associativity") ways," \
        "$(cat "$index/coherency_line_size")-byte lines," \
        "shared by CPUs $(cat "$index/shared_cpu_list")"
done

echo
echo "== Memory seen by this system"
free -h

echo
echo "== Tools"
for tool in clang++ g++ cmake; do
    "$tool" --version | sed -n 1p
done

echo
echo "== OpenMP variables set in the environment"
env | grep -E '^(OMP|KMP|GOMP)_' | sort || echo "none"

# The values below are those in use, as each runtime reports them. A runtime can report
# OMP_WAIT_POLICY=PASSIVE when the variable is not set and still let the threads spin before
# they sleep: KMP_BLOCKTIME and GOMP_SPINCOUNT tell for how long.
for cxx in clang++ g++; do
    "$cxx" -fopenmp "$tmp/empty.cpp" -o "$tmp/$cxx"
    echo
    echo "== OpenMP runtime of $cxx"
    ldd "$tmp/$cxx" | awk '/libg?omp/ { print $1 }'
    "$cxx" -fopenmp -dM -E -x c++ /dev/null | awk '$2 == "_OPENMP" { print "_OPENMP " $3 }'
    case "$cxx" in
        clang++) KMP_SETTINGS=1 "$tmp/$cxx" 2>&1 | sed -n '/^Effective settings/,$p' ;;
        g++) OMP_DISPLAY_ENV=verbose "$tmp/$cxx" 2>&1 ;;
    esac | grep -E 'KMP_BLOCKTIME|GOMP_SPINCOUNT|OMP_WAIT_POLICY' | sed 's/^ *//'
done
