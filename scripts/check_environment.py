import importlib.util
import sys

print("Python:", sys.version)
for name in ("torch", "torchvision", "numpy", "matplotlib", "sklearn", "tqdm"):
    print(f"{name}: {'installed' if importlib.util.find_spec(name) else 'missing'}")
try:
    import torch
    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    print("Torch CUDA build:", torch.version.cuda)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
except Exception as exc:
    print("PyTorch import failed:", repr(exc))
