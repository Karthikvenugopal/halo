#!/usr/bin/env bash
# Build in the unmodified 1.3.0 Blackwell image with its stock g++ 13.3.0.
set -euo pipefail
here=$(cd "$(dirname "$0")/../../halo/data/preprocessed" && pwd)
dest=${1:?supply an empty build directory outside the checkout}
mkdir -p "$dest"
dest=$(cd "$dest" && pwd)
cd "$here"
g++ -O3 -std=c++17 -march=x86-64-v3 -fno-ident -fPIC -shared -Wall -Wextra -Werror \
  -Wl,--build-id=none ranked_text/encode.cc ranked_text/pack.cc -o "$dest/linux-x86_64.so"
sha256sum "$dest/linux-x86_64.so"
cmp "$dest/linux-x86_64.so" ranked_text/linux-x86_64.so
