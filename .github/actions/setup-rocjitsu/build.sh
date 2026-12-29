#!/usr/bin/env bash
# Build rocjitsu into <directory>. It works in that directory alone, and in the image it is built in.
#
# Usage: build.sh <directory>
set -euo pipefail

key='https://keyserver.ubuntu.com/pks/lookup?op=get&options=mr&search=0xC8EC952E2A0E1FBDC5090F6A2C277A0A352154E5'
# the cores of a runner aklr-cpu, for nproc, which tells those of its node otherwise
[[ -e /dev/kfd ]] || export OMP_NUM_THREADS=8

# It takes a C++ library with std::format, which an image of Ubuntu 22.04 lacks. What runs is given that library.
if ! g++ -std=c++20 -fsyntax-only -x c++ - <<< '#include <format>' 2> /dev/null; then
  codename=$(sed -n 's/^VERSION_CODENAME=//p' /etc/os-release)
  curl -fsSL "$key" -o /etc/apt/trusted.gpg.d/toolchain.asc
  echo "deb https://ppa.launchpadcontent.net/ubuntu-toolchain-r/test/ubuntu $codename main" \
    > /etc/apt/sources.list.d/toolchain.list
  apt-get update -q
  apt-get install -yq g++-13
  export CC=gcc-13 CXX=g++-13
fi
bash scripts/install_rocjitsu.sh "$1"
cp -L "$("${CXX:-g++}" -print-file-name=libstdc++.so.6)" "$1"/rocjitsu-*/lib/
