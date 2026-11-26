"""Run each store pattern once (after a warm-up launch) so rocprofv3 can count its requests; patterns as JSON in argv[1]."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402

import kernel as K  # noqa: E402

for W, L, CB, P, total in json.loads(sys.argv[1]):
    f, c = K.make(W, L, CB, P, total)
    f()
    torch.cuda.synchronize()
