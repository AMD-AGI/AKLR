import torch, time, sys
a = torch.empty(4096, 4096, dtype=torch.bfloat16, device="cuda"); b = torch.empty_like(a)
a.fill_(1); b.fill_(1); torch.cuda.synchronize()
open(sys.argv[1], "w").write("ready")
time.sleep(3600)
