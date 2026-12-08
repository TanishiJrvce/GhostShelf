"""GPU setup for MenuChoice runs on the local RTX 4050 (CUDA through PyTorch).

* cuDNN autotuning on: picks the fastest GRU / matmul kernels for our fixed tensor shapes.
* TF32 on for float32 maths: used only by the neural layers (encoder, alpha head). The exact
  fixed-effects solver and the menu network run in float64, which TF32 does not touch.
* Reports the device and free memory, so every log records what it ran on.
"""
import torch


def setup(verbose: bool = True) -> str:
    if not torch.cuda.is_available():
        if verbose:
            print("GPU: CUDA not available, running on CPU", flush=True)
        return "cpu"
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    free, total = torch.cuda.mem_get_info()
    if verbose:
        p = torch.cuda.get_device_properties(0)
        print(f"GPU: {p.name}, compute capability {p.major}.{p.minor}, {total / 2**30:.1f} GB "
              f"({free / 2**30:.1f} GB free), CUDA {torch.version.cuda}, torch {torch.__version__}", flush=True)
    return "cuda"


def release():
    """Return cached GPU memory to the device. The float64 exact solver leaves gigabytes reserved in
    PyTorch's cache; the neural layer trained next needs that room on a 6 GB card."""
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def memory_note() -> str:
    if not torch.cuda.is_available():
        return ""
    return f"GPU memory: peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB"


if __name__ == "__main__":   # python -m menuchoice.gpu : a quick check that CUDA works
    setup()
    x = torch.randn(4096, 4096, device="cuda")
    torch.cuda.synchronize()
    import time
    t = time.time()
    for _ in range(10):
        y = x @ x
    torch.cuda.synchronize()
    print(f"10 float32 matmuls of 4096x4096: {time.time() - t:.3f}s; {memory_note()}")
