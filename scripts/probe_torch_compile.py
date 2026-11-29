"""Phase 7 step 0: does torch.compile (Inductor + triton-windows) work on each GPU here?

Compiles a toy MLP, runs forward + backward + a fused AdamW step under bf16 autocast on every
CUDA device, and prints one line per device. The result sets `compile:` in configs/models.yaml.

    python scripts/probe_torch_compile.py
"""

import sys
import time
import traceback

import torch
from torch import nn


def probe(dev: torch.device) -> str:
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 3)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=True)
    cmodel = torch.compile(model)
    x = torch.randn(256, 64, device=dev)
    y = torch.randint(0, 3, (256,), device=dev)
    t0 = time.perf_counter()
    losses = []
    for _ in range(20):
        with torch.autocast(dev.type, dtype=torch.bfloat16):
            loss = nn.functional.cross_entropy(cmodel(x), y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
    took = time.perf_counter() - t0
    assert losses[-1] < losses[0], f"loss did not fall: {losses[0]:.4f} -> {losses[-1]:.4f}"
    return f"OK  loss {losses[0]:.4f} -> {losses[-1]:.4f}, 20 steps incl. compile {took:.1f}s"


def main() -> int:
    print(f"torch {torch.__version__} from {torch.__file__}")
    print(f"python {sys.version.split()[0]}, cuda {torch.version.cuda}")
    try:
        import triton

        print(f"triton {triton.__version__}")
    except ImportError as e:
        print(f"triton missing: {e}")
    if not torch.cuda.is_available():
        print("no CUDA device")
        return 1
    bad = 0
    for i in range(torch.cuda.device_count()):
        dev = torch.device(f"cuda:{i}")
        name = torch.cuda.get_device_name(i)
        cap = torch.cuda.get_device_capability(i)
        try:
            print(f"cuda:{i} {name} sm_{cap[0]}{cap[1]}: {probe(dev)}")
        except Exception:
            bad += 1
            print(f"cuda:{i} {name} sm_{cap[0]}{cap[1]}: FAIL")
            traceback.print_exc()
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
