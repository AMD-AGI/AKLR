"""One file a campaign returns, read as the campaign's user: collect-outputs in manager.py runs this, from its
stdin, as `python3 -I - PATH MAX_BYTES`, since the campaign's user cannot read root's checkout.

It writes to stdout the regular file at the absolute PATH, no more than MAX_BYTES and a byte, and exits
nonzero when any directory on the way or the file itself is a symbolic link, or the file is not regular.
"""

import os
import stat
import sys

path, max_bytes = sys.argv[1], int(sys.argv[2])
parts = path.split("/")[1:]
if not path.startswith("/") or not parts or any(part in ("", ".", "..") for part in parts):
    sys.exit(2)
directory = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
for part in parts[:-1]:
    directory = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
file = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
if not stat.S_ISREG(os.fstat(file).st_mode):
    sys.exit(1)
left = max_bytes + 1
while left > 0:
    chunk = os.read(file, min(left, 1 << 20))
    if not chunk:
        break
    sys.stdout.buffer.write(chunk)
    left -= len(chunk)
