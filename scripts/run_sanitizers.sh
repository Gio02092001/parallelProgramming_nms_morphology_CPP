#!/usr/bin/env bash
# Build and test the project with ThreadSanitizer, AddressSanitizer and
# UndefinedBehaviorSanitizer. Each of these builds also runs a program with a deliberate bug,
# which its sanitizer must report.
# Usage: bash scripts/run_sanitizers.sh
# Exit status: 0 if the three builds pass all their tests, otherwise that of the first failure.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# ThreadSanitizer needs clang++ with libarcher; g++ runs the other two.
bash "$root/scripts/build.sh" clang vec -DPP_SANITIZER=thread
bash "$root/scripts/build.sh" gcc vec -DPP_SANITIZER=address
bash "$root/scripts/build.sh" gcc vec -DPP_SANITIZER=undefined

echo "All three sanitizer builds passed."
