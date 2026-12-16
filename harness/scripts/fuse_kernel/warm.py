"""Read a model's weights into the page cache, then say how much of them it holds.

    python3 warm.py MODEL_DIR [READERS]    (READERS 0: only count what the cache holds)

vLLM loads safetensors through mmap, one page fault at a time: Kimi-K3's 96 shards took 17 s each from the disk
(about 25 minutes, the 8 cards idle under their lock) and 163 s from the page cache. Run it on the node before the
lock (`gpu_task.sh warm`), or inside one (`serve_trace.sh --warm`). It stops reading while 250 GB are still free, for
what the server pins, checking by the 64 MB chunk: by the file, 48 readers of 16 GB shards had 768 GB in flight past
the check. On a 2.75 TB node (kernel 6.5) kswapd took back a terabyte of a warm read and left 1.5 TB free: 35% held,
and the load ran cold. So it ends by counting the pages the cache holds (mincore, no read) and warns under 90%.
"""

from __future__ import annotations

import ctypes
import mmap
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

KEEP_FREE_GB = 250


def free_gb() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemFree"):
                return int(line.split()[1]) / 1048576
    return 0.0


STOPPED: list[str] = []  # files whose read stopped at the host's free-memory floor


def read(path: str) -> int:
    done = 0
    with open(path, "rb", buffering=0) as f:
        while chunk := f.read(64 << 20):
            done += len(chunk)
            if free_gb() < KEEP_FREE_GB:
                STOPPED.append(path)
                break
    return done


_libc = ctypes.CDLL(None, use_errno=True)
_libc.mmap.restype = ctypes.c_void_p
_libc.mmap.argtypes = [
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_long,
]
_libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]


def cached(path: str) -> int:
    """Bytes of the file in the page cache, by mincore: nothing is read."""
    size = os.path.getsize(path)
    if not size:
        return 0
    fd = os.open(path, os.O_RDONLY)
    try:
        addr = _libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
        if addr in (None, ctypes.c_void_p(-1).value):
            return 0
        pages = -(-size // mmap.PAGESIZE)
        vec = (ctypes.c_ubyte * pages)()
        _libc.mincore(ctypes.c_void_p(addr), size, vec)
        _libc.munmap(ctypes.c_void_p(addr), size)
        return min(size, (pages - bytes(vec).count(0)) * mmap.PAGESIZE)  # the last page is partly the file
    finally:
        os.close(fd)


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__.strip())
        return 0 if argv else 2
    model, readers = argv[0], int(argv[1]) if len(argv) > 1 else 48
    files = sorted(os.path.join(r, n) for r, _, names in os.walk(model, followlinks=True) for n in names)
    total = sum(os.path.getsize(p) for p in files)
    if not total:
        print(f"WARNING: no files under {model} to warm")
        return 1
    if readers == 0:  # count only, nothing read: what the cache still holds when the lock comes
        held = 100 * sum(map(cached, files)) // total
        print(
            f"the page cache holds {held}% of the weights (counted, nothing read); host memory free {free_gb():.0f} GB"
        )
        if held < 90:
            print(
                "WARNING: the cache holds under 90% of the weights: something on the node took back what a warm "
                "read (a Kimi-K3 test: 81% after the warm, 22% when its lock came 14 minutes later, 14.5 s a shard "
                "cold); the load reads the rest cold, the lock's minutes with it"
            )
        return 0
    t0 = time.time()
    with ThreadPoolExecutor(readers) as pool:
        got = sum(pool.map(read, files))
    held = 100 * sum(map(cached, files)) // total
    print(
        f"warmed {got / 1e9:.0f} GB of the weights with {readers} readers in {time.time() - t0:.0f} s; the page cache"
        f" holds {held}% of them; host memory free {free_gb():.0f} GB"
    )
    if held < 90:
        why = (
            f"{len(STOPPED)} files' reads stopped at the host's free-memory floor ({KEEP_FREE_GB} GB: a server "
            "beside it holds the rest)"
            if STOPPED
            else "every file was read whole: the kernel took pages back as the read went on"
        )
        print(f"WARNING: the cache holds under 90% of the weights ({why}): the load reads the rest cold")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
