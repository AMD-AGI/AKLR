#!/usr/bin/env bash
# Build ROCm's rocjitsu and rj_waitcheck, which the race and waitcheck tasks of the evaluation run, from
# ROCm/rocm-systems at a pinned commit, and install them into <prefix>/bin, and rocjitsu's Python API into
# the environment of python3. Builds nothing where that commit is installed already.
#
#   bash scripts/install_rocjitsu.sh <prefix>
#   export PATH=<prefix>/bin:$PATH
#
# Needs git, cmake, and a C++20 compiler with std::format, such as g++ 13; name another by CXX and CC.
set -euo pipefail

repo=https://github.com/ROCm/rocm-systems.git
rev=916a11b83be1ec2a23ae4230912b1568cf720a59
tools=(rocjitsu rj_waitcheck)

[[ $# -eq 1 ]] || { echo "usage: install_rocjitsu.sh <prefix>" >&2; exit 2; }
mkdir -p "$1/bin"
prefix=$(cd "$1" && pwd -P)
dist=$prefix/rocjitsu-$rev
if [[ -e $dist/installed ]]; then
  python3 -m pip install -q "$dist/python"
  echo "${tools[*]} at $rev are already in $prefix/bin"
  exit 0
fi

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
git init -q "$work/src"
git -C "$work/src" remote add origin "$repo"
git -C "$work/src" sparse-checkout set --cone emulation/rocjitsu runtimes/api-headers
git -C "$work/src" fetch -q --depth 1 --filter=blob:none origin "$rev"
git -C "$work/src" -c advice.detachedHead=false checkout -q FETCH_HEAD

# an image's own include paths would come before the headers of this commit
unset CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH
jobs=$(nproc)
rm -rf "$dist"
cmake -S "$work/src/emulation/rocjitsu" -B "$work/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
  -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_INSTALL_PREFIX="$dist"
cmake --build "$work/build" --parallel "$((jobs < 32 ? jobs : 32))"
cmake --install "$work/build"

for tool in "${tools[@]}"; do
  # the emulated GPU is device 0: a mask that names another of the machine's GPUs would hide it
  cat >"$prefix/bin/$tool" <<END
#!/usr/bin/env bash
export LD_LIBRARY_PATH="$dist/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL
exec "$dist/bin/$tool" "\$@"
END
  chmod +x "$prefix/bin/$tool"
  "$prefix/bin/$tool" --help >/dev/null
done
# where the Python API looks for the emulator's configs: beside the bin/ it finds the emulator in
mkdir -p "$prefix/share"
ln -sfn "$dist/share/rocjitsu" "$prefix/share/rocjitsu"
cp -r "$work/src/emulation/rocjitsu/python" "$dist/python"
python3 -m pip install -q "$dist/python"
touch "$dist/installed"  # last, so an install that died is done again
echo "${tools[*]} at $rev are installed in $prefix/bin"
