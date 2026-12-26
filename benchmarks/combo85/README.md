# Combo85 eight-GPU benchmark snapshot

The enabled run on eight MI355X devices reported 78.1% GPU busy over
1,186.4 seconds of Bench. The external sampler recorded 78.3% during
Bench and 75.9% across the job. The run used the exact checkout below
plus a FlyDSL compile hook and CPU-generated key maps. The original
summary, dispatch checks and sampler output are in `evidence/` after unpacking.

## Restore in a separate directory

Run from the repository root with full Git history, including
`bafc1559a5100d2464e2ffd1a55ce5636be66494`, the parent of the snapshot.

```bash
set -eu
src="$PWD/benchmarks/combo85"
dest=$(mktemp -d)
git bundle verify "$src/snap-2125.bundle"
git init -q "$dest/snap-2125"
git -C "$dest/snap-2125" fetch --no-tags "$PWD" bafc1559a5100d2464e2ffd1a55ce5636be66494
git -C "$dest/snap-2125" fetch --no-tags "$src/snap-2125.bundle" HEAD
git -C "$dest/snap-2125" checkout --detach FETCH_HEAD
test "$(git -C "$dest/snap-2125" rev-parse HEAD)" = 98a64c5c83777e400a988329a0d8691c8cc5c2fc
for archive in kit maps references; do
    tar -xJf "$src/$archive.tar.xz" -C "$dest"
done
(cd "$dest/kit" && sha256sum --quiet -c scripts.sha256)
echo "$dest"
```

## Replay inputs

The original driver runs control, shadow and enabled in order. See
`kit/README.md` for the host paths and checks. The GPU scripts assume
a disposable job container and reset its workspace and caches. The hook
uses FlyDSL 0.5.3's private `_compile_impl` and requires the admitted maps.

The compiled CPU cache is external. The frozen maps require the following
SHA-256 values from `prep4-2125/rt/precompile/`.

```text
1e2e6f6a064ce294a0deb17c6b071d8bda3efc656727d09f5161d5c055bddd12  bench-cache.tar
fb3f4ce178f1edcfd8897a8c958981a1cc0dc805ae9dce534d6008caa018de85  manifest.json
```

A fresh CPU build with `clk-e2e/prep_local.sh` can yield different bytes.
In that case rebuild the maps and repeat shadow admission for that cache.
