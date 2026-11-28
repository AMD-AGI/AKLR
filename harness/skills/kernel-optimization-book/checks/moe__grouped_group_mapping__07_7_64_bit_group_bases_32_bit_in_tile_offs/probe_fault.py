"""Child process of check_2: one wave loads through an empty group's descriptor placed at the end of a lone
allocation of SIZE bytes, DIST bytes past it. Prints the values read and the record count; a GPU memory fault
kills this process (the parent reads its exit status)."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch, gd

size, dist, clamp = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
L = gd.lib()
x = torch.full((size // 2,), 0x1234, dtype=torch.int16, device="cuda")
out = torch.zeros(64, dtype=torch.int16, device="cuda")
nrec = torch.zeros(1, dtype=torch.int32, device="cuda")
rc = L.launch_empty(x.data_ptr(), size, 0, 256, dist, clamp, out.data_ptr(), nrec.data_ptr())
torch.cuda.synchronize()
print(json.dumps({"rc": rc, "nrec": int(nrec.item()) & 0xFFFFFFFF, "nonzero": int((out != 0).sum())}))
