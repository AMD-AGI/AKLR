#!/usr/bin/env bash
# Install the pinned tools AKLR's validators run into <prefix>/bin: Volta (francois141/ptx_verifier), the prover of
# verify, and rocJITsu and rj_waitcheck (ROCm/rocm-systems emulation/rocjitsu), the emulator and the static wait
# checker of sanitize. Shared by CI's GPU jobs and local runs; the pins live here alone. Each tool is skipped when it is
# installed at its pin already. Put <prefix>/bin on PATH afterwards.
#
#   bash .github/scripts/install_validation_deps.sh [--only all|volta|rocjitsu|waitcheck] <prefix>
set -euo pipefail

volta_repo=https://github.com/francois141/ptx_verifier
volta_rev=886c9fd117cc2969a8a0709fd2f860dbf8d32f19
volta_toolchain=1.100.0
rocm_systems_repo=https://github.com/ROCm/rocm-systems.git
# ROCm/rocm-systems#17911's head: #17910, #18015 (the direct-to-LDS write observer) and #17911 (read-time, value-aware
# LDS write-after-write).
rocjitsu_rev=32557c8c58946a97395922e7b9c69abcb3cff680
# ROCm/rocm-systems#18038's head: rj_waitcheck, the static wait dependency checker of AMDHSA code objects.
waitcheck_rev=3a7e21a106660bd024a3104ca5f9dd78c3faf19e

usage() {
  echo "usage: install_validation_deps.sh [--only all|volta|rocjitsu|waitcheck] <prefix>" >&2
  exit 2
}

die() {
  echo "install_validation_deps.sh: error: $*" >&2
  exit 1
}

only=all
prefix=
while (($#)); do
  case $1 in
    --only) (($# >= 2)) || usage; only=$2; shift 2 ;;
    --only=*) only=${1#--only=}; shift ;;
    -h | --help) usage ;;
    -*) usage ;;
    *) [[ -z $prefix ]] || usage; prefix=$1; shift ;;
  esac
done
[[ -n $prefix ]] || usage
case $only in all | volta | rocjitsu | waitcheck) ;; *) usage ;; esac

mkdir -p "$prefix/bin"
prefix=$(cd "$prefix" && pwd -P)
mkdir -p "$prefix/.build"
build_root=$(mktemp -d "$prefix/.build/run.XXXXXX")
cleanup() {
  rm -rf "$build_root"
  rmdir "$prefix/.build" 2>/dev/null || true
}
trap cleanup EXIT

work_dir() { # <name>: a scratch directory under <prefix>/.build, removed on exit
  mkdir -p "$build_root/$1"
  echo "$build_root/$1"
}

need() { # <command>...
  local tool
  for tool; do
    command -v "$tool" >/dev/null || die "$tool is not on PATH"
  done
}

install_volta() {
  # cargo's record is the one the verify report reads the commit from: keep <prefix>/.crates.toml.
  if grep -qs "^\"volta_cli [^\"]*#$volta_rev)\"" "$prefix/.crates.toml" && [[ -x $prefix/bin/volta ]]; then
    echo "Volta at $volta_rev already in $prefix/bin"
    return
  fi
  need curl
  # Built by a pinned Rust toolchain of its own under <prefix>, whatever cargo the image has.
  export RUSTUP_HOME=$prefix/rustup CARGO_HOME=$prefix/cargo
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y -q --no-modify-path --profile minimal --default-toolchain "$volta_toolchain"
  CARGO_FEATURE_C_NO_TESTS=1 "$CARGO_HOME/bin/cargo" install -q --locked --root "$prefix" \
    --git "$volta_repo" --rev "$volta_rev" volta_cli
  echo "Volta at $volta_rev installed in $prefix/bin"
}

installed_at() { # <stamp> <rev> <file>...: the stamp names <rev> and every file is executable
  local stamp=$1 rev=$2 file
  shift 2
  [[ -f $stamp && $(<"$stamp") == "$rev" ]] || return 1
  for file; do
    [[ -x $file ]] || return 1
  done
}

checkout_rocjitsu() { # <rev> <dir>: emulation/rocjitsu and the runtime API headers it builds against, nothing else
  local rev=$1 dir=$2
  need git
  git init -q "$dir"
  git -C "$dir" remote add origin "$rocm_systems_repo"
  git -C "$dir" sparse-checkout set --cone emulation/rocjitsu runtimes/api-headers
  git -C "$dir" fetch -q --depth 1 --filter=blob:none origin "$rev"
  git -C "$dir" -c advice.detachedHead=false checkout -q FETCH_HEAD
}

cmake_args=()
build_jobs=
find_compilers() { # <probe dir>: sets cmake_args to the first C++20 compiler with std::format and its C compiler
  local probe_dir=$1 cxx cc major
  for cxx in ${CXX:+"$CXX"} g++-14 g++-13 /opt/rocm/llvm/bin/clang++ clang++ g++; do
    command -v "$cxx" >/dev/null || continue
    if [[ $(basename "$cxx") == g++ ]]; then
      major=$("$cxx" -dumpfullversion -dumpversion | cut -d. -f1)
      ((major >= 13)) || continue
    fi
    case $(basename "$cxx") in
      *clang++*) cc=$(dirname "$cxx")/$(basename "$cxx" | sed 's/clang++/clang/') ;;
      *g++*) cc=$(dirname "$cxx")/$(basename "$cxx" | sed 's/g++/gcc/') ;;
      *) cc=${CC:-cc} ;;
    esac
    [[ $cxx == */* ]] || cc=$(basename "$cc")
    [[ $cxx != "${CXX:-}" || -z ${CC:-} ]] || cc=$CC
    command -v "$cc" >/dev/null || continue
    if "$cxx" -std=c++20 "$probe_dir/probe.cpp" -o "$probe_dir/probe" 2>/dev/null && "$probe_dir/probe"; then
      cmake_args=(-DCMAKE_C_COMPILER="$(command -v "$cc")" -DCMAKE_CXX_COMPILER="$(command -v "$cxx")")
      return 0
    fi
  done
  return 1
}

add_toolchain_ppa() { # <os-release> <keyring> <source-list>: register ppa:ubuntu-toolchain-r/test without add-apt-repository
  local os_release=$1 keyring=$2 source_list=$3
  local codename key_url='https://keyserver.ubuntu.com/pks/lookup?op=get&search=0x60C317803A41BA51845E371A1E9377A2BA9EF27F'
  codename=$(awk -F= '
    $1 == "UBUNTU_CODENAME" || $1 == "VERSION_CODENAME" { gsub(/["'\'']/, "", $2); v[$1] = $2 }
    END { print (v["UBUNTU_CODENAME"] != "" ? v["UBUNTU_CODENAME"] : v["VERSION_CODENAME"]) }
  ' "$os_release")
  [[ -n $codename ]] || die "cannot determine Ubuntu codename from $os_release to add ppa:ubuntu-toolchain-r/test"
  apt-get install -y -q --no-install-recommends ca-certificates curl gnupg
  mkdir -p "$(dirname "$keyring")" "$(dirname "$source_list")"
  curl --proto '=https' --tlsv1.2 -fsSL "$key_url" | gpg --batch --yes --dearmor -o "$keyring.tmp"
  chmod 0644 "$keyring.tmp"
  mv -f "$keyring.tmp" "$keyring"
  printf 'deb [signed-by=%s] https://ppa.launchpadcontent.net/ubuntu-toolchain-r/test/ubuntu %s main\n' \
    "$keyring" "$codename" >"$source_list"
}

apt_install() { # <package>...: as root on Debian/Ubuntu; g++-13 from ppa:ubuntu-toolchain-r/test when the default
  # repositories lack it (Ubuntu 22.04, the base of the ROCm images)
  export DEBIAN_FRONTEND=noninteractive
  echo "Installing $* with apt-get"
  apt-get update -q
  if [[ " $* " == *" g++-13 "* ]] && ! apt-cache policy g++-13 | grep -q 'Candidate: [^(]'; then
    add_toolchain_ppa /etc/os-release \
      /usr/share/keyrings/ubuntu-toolchain-r-test.gpg \
      /etc/apt/sources.list.d/ubuntu-toolchain-r-test.list
    apt-get update -q
  fi
  apt-get install -y -q --no-install-recommends "$@"
}

configure_toolchain() { # sets cmake_args and build_jobs once: a C++20 compiler with std::format, ninja if present
  ((${#cmake_args[@]} == 0)) || return 0
  need cmake
  local probe_dir packages=() compiler=found
  probe_dir=$(work_dir cxx-probe)
  cat >"$probe_dir/probe.cpp" <<'EOF'
#include <concepts>
#include <format>
#include <span>
template <std::integral T> consteval T twice(T value) { return value * 2; }
int main() { return std::format("{}", twice(10)).size() == 2 ? 0 : 1; }
EOF
  if ! find_compilers "$probe_dir"; then
    compiler=
    packages=(gcc-13 g++-13)
    command -v ninja >/dev/null || packages+=(ninja-build)
  fi
  if command -v dpkg-query >/dev/null && ! dpkg-query -W -f='${Status}' zlib1g-dev 2>/dev/null | grep -q 'ok installed'; then
    packages+=(zlib1g-dev)
  fi
  if ((${#packages[@]})) && [[ $(id -u) -eq 0 ]] && command -v apt-get >/dev/null; then
    apt_install "${packages[@]}"
    if [[ -z $compiler ]] && find_compilers "$probe_dir"; then
      compiler=found
    fi
  fi
  [[ -n $compiler ]] || die "rocJITsu needs a C++20 compiler with std::format (g++ 13 or later, or a clang++ whose" \
    "standard library has <format>); tried ${CXX:+$CXX, }g++-14, g++-13, /opt/rocm/llvm/bin/clang++, clang++, g++." \
    "Run this script as root on Debian/Ubuntu to install g++-13 with apt-get, or install one and set CXX and CC."
  echo "rocJITsu builds with ${cmake_args[1]#*=} and ${cmake_args[0]#*=}"
  ! command -v ninja >/dev/null || cmake_args+=(-G Ninja)
  cmake_args+=(-DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DCMAKE_INSTALL_LIBDIR=lib)
  build_jobs=${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}
  ((build_jobs <= 32)) || build_jobs=32
}

check_links() { # <binary> <library dir>: every shared library it needs resolves
  local missing
  missing=$(LD_LIBRARY_PATH="$2${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ldd "$1" | grep 'not found' || true)
  [[ -z $missing ]] || die "$1 misses shared libraries:"$'\n'"$missing"
}

install_rocjitsu() {
  local dist=$prefix/rocjitsu-dist src build
  if installed_at "$prefix/.rocjitsu.rev" "$rocjitsu_rev" "$prefix/bin/rocjitsu" "$dist/bin/rocjitsu"; then
    echo "rocJITsu at $rocjitsu_rev already in $prefix/bin"
    return
  fi
  configure_toolchain
  src=$(work_dir rocjitsu-src)
  build=$(work_dir rocjitsu-build)
  checkout_rocjitsu "$rocjitsu_rev" "$src"
  # Clear container CPATH/C*_INCLUDE_PATH so rocJITsu compiles against its own runtimes/api-headers.
  env -u CPATH -u C_INCLUDE_PATH -u CPLUS_INCLUDE_PATH cmake -S "$src/emulation/rocjitsu" -B "$build" "${cmake_args[@]}" -DCMAKE_INSTALL_PREFIX="$dist"
  env -u CPATH -u C_INCLUDE_PATH -u CPLUS_INCLUDE_PATH cmake --build "$build" --parallel "$build_jobs"
  rm -rf "$dist" "$prefix/.rocjitsu.rev"
  cmake --install "$build"
  [[ -x $dist/bin/rocjitsu ]] || die "the rocJITsu build installed no $dist/bin/rocjitsu"
  check_links "$dist/bin/rocjitsu" "$dist/lib"
  mkdir -p "$prefix/share/rocjitsu/configs"
  cp -R "$dist/share/rocjitsu/configs/." "$prefix/share/rocjitsu/configs/"
  # The simulated GPU is agent 0: a mask of the physical GPUs (a CI job's device) would filter it out.
  cat >"$prefix/bin/rocjitsu" <<EOF
#!/usr/bin/env bash
# rocJITsu at $rocjitsu_rev, installed by .github/scripts/install_validation_deps.sh.
export LD_LIBRARY_PATH="$dist/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
export ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0 GPU_DEVICE_ORDINAL=0
exec "$dist/bin/rocjitsu" "\$@"
EOF
  chmod +x "$prefix/bin/rocjitsu"
  echo "$rocjitsu_rev" >"$prefix/.rocjitsu.rev"
  rm -rf "$src" "$build"
  echo "rocJITsu at $rocjitsu_rev installed in $prefix/bin"
}

install_waitcheck() {
  local dist=$prefix/rocjitsu-waitcheck-dist src build binary
  if installed_at "$prefix/.rj_waitcheck.rev" "$waitcheck_rev" "$prefix/bin/rj_waitcheck" "$dist/bin/rj_waitcheck"; then
    echo "rj_waitcheck at $waitcheck_rev already in $prefix/bin"
    return
  fi
  configure_toolchain
  src=$(work_dir waitcheck-src)
  build=$(work_dir waitcheck-build)
  checkout_rocjitsu "$waitcheck_rev" "$src"
  # Without a system zstd the build fetches and links a pinned static copy.
  env -u CPATH -u C_INCLUDE_PATH -u CPLUS_INCLUDE_PATH cmake -S "$src/emulation/rocjitsu" -B "$build" "${cmake_args[@]}"
  env -u CPATH -u C_INCLUDE_PATH -u CPLUS_INCLUDE_PATH cmake --build "$build" --parallel "$build_jobs" --target rj_waitcheck rocjitsu_waitcheck
  binary=$(find "$build" -type f -name rj_waitcheck -perm -u+x -print -quit)
  [[ -n $binary ]] || die "the rj_waitcheck build produced no rj_waitcheck under $build"
  rm -rf "$dist" "$prefix/.rj_waitcheck.rev"
  mkdir -p "$dist/bin" "$dist/lib"
  cp "$binary" "$dist/bin/rj_waitcheck"
  # librocjitsu_waitcheck and any other library of the build rj_waitcheck links against.
  find "$build" \( -type f -o -type l \) -name 'librocjitsu*.so*' -exec cp -P {} "$dist/lib/" \;
  compgen -G "$dist/lib/librocjitsu_waitcheck.so*" >/dev/null \
    || die "the rj_waitcheck build produced no librocjitsu_waitcheck.so under $build"
  rm -rf "$src" "$build"
  check_links "$dist/bin/rj_waitcheck" "$dist/lib"
  cat >"$prefix/bin/rj_waitcheck" <<EOF
#!/usr/bin/env bash
# rj_waitcheck at $waitcheck_rev, installed by .github/scripts/install_validation_deps.sh.
export LD_LIBRARY_PATH="$dist/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
exec "$dist/bin/rj_waitcheck" "\$@"
EOF
  chmod +x "$prefix/bin/rj_waitcheck"
  echo "$waitcheck_rev" >"$prefix/.rj_waitcheck.rev"
  echo "rj_waitcheck at $waitcheck_rev installed in $prefix/bin"
}

[[ $only != all && $only != volta ]] || install_volta
[[ $only != all && $only != rocjitsu ]] || install_rocjitsu
[[ $only != all && $only != waitcheck ]] || install_waitcheck
