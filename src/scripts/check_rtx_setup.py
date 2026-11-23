"""Diagnostic local RTX / PyTorch. Aucun entraînement ni téléchargement.

Depuis le dossier workspace : uv run --no-sync python check_rtx_setup.py
Ou dans le notebook utilisant le même environnement : %run check_rtx_setup.py
Un rapport diagnostic_rtx.json est enregistré à côté de ce script.
"""
import gc
import importlib
import importlib.metadata
import json
import os
import platform
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    report = {
        "system": {"os": platform.platform(), "processor": platform.processor(),
                   "logical_cpus": os.cpu_count(), "python": sys.version,
                   "python_executable": sys.executable, "working_directory": str(Path.cwd())},
        "packages": {}, "checks": {},
    }
    for package in ("torch", "torchvision", "ultralytics", "numpy", "opencv-python",
                    "matplotlib", "pyyaml", "pandas", "ipykernel"):
        try:
            report["packages"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            report["packages"][package] = "NOT INSTALLED"
    try:
        import psutil
        report["system"]["ram_gib"] = round(psutil.virtual_memory().total / 1024**3, 1)
        report["system"]["ram_available_gib"] = round(psutil.virtual_memory().available / 1024**3, 1)
    except ImportError:
        report["system"]["ram_gib"] = "psutil unavailable"

    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            result = subprocess.run(
                [smi, "--query-gpu=name,driver_version,memory.total,memory.free", "--format=csv"],
                capture_output=True, text=True, timeout=20, check=True,
            )
            report["nvidia_smi"] = result.stdout.strip()
        except Exception as error:
            report["nvidia_smi"] = str(error)
    else:
        report["nvidia_smi"] = "Not found in PATH; check the NVIDIA driver installation."

    torch = None
    try:
        import torch
        report["cuda"] = {"pytorch_cuda_build": torch.version.cuda,
                          "available": torch.cuda.is_available(),
                          "device_count": torch.cuda.device_count(),
                          "cudnn": torch.backends.cudnn.version()}
        if not torch.cuda.is_available():
            report["checks"]["cuda_calculation"] = "FAIL: CUDA unavailable in this Python environment"
        else:
            report["cuda"]["devices"] = [
                {"index": i, "name": torch.cuda.get_device_name(i),
                 "vram_gib": round(torch.cuda.get_device_properties(i).total_memory / 1024**3, 2),
                 "compute_capability": list(torch.cuda.get_device_capability(i))}
                for i in range(torch.cuda.device_count())
            ]
            # Small synthetic operation and backward pass; no model or dataset.
            x = torch.randn(256, 256, device="cuda:0", requires_grad=True)
            loss = (x @ x.T).square().mean()
            loss.backward()
            torch.cuda.synchronize()
            if not torch.isfinite(loss).item() or not torch.isfinite(x.grad).all().item():
                raise RuntimeError("Nonfinite result or gradient")
            report["checks"]["cuda_calculation"] = "PASS: CUDA computation and backward pass"
            del x, loss
    except Exception as error:
        report["checks"]["cuda_calculation"] = f"FAIL: {type(error).__name__}: {error}"

    try:
        import torchvision
        from torchvision.ops import nms
        if torch is not None and torch.cuda.is_available():
            boxes = torch.tensor([[0., 0., 10., 10.], [1., 1., 9., 9.]], device="cuda:0")
            scores = torch.tensor([0.9, 0.8], device="cuda:0")
            indices = nms(boxes, scores, 0.5)
            torch.cuda.synchronize()
            if indices.tolist() != [0]:
                raise RuntimeError("Unexpected NMS result")
            report["checks"]["torchvision_cuda"] = "PASS"
            del boxes, scores, indices
        else:
            report["checks"]["torchvision_cuda"] = "NOT TESTED: CUDA unavailable"
    except Exception as error:
        report["checks"]["torchvision_cuda"] = f"FAIL: {type(error).__name__}: {error}"

    for module in ("ultralytics", "cv2", "numpy", "yaml", "matplotlib", "pandas"):
        try:
            importlib.import_module(module)
            report["checks"][f"import_{module}"] = "PASS"
        except Exception as error:
            report["checks"][f"import_{module}"] = f"FAIL: {type(error).__name__}: {error}"
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
    gpu_ok = all(report["checks"].get(key, "").startswith("PASS")
                 for key in ("cuda_calculation", "torchvision_cuda", "import_ultralytics"))
    report["conclusion"] = (
        "GPU checks passed. This verifies the software stack, not full YOLO training or batch capacity."
        if gpu_ok else "GPU environment not validated; inspect failed checks before training."
    )
    output = Path(__file__).resolve().with_name("diagnostic_rtx.json")
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nReport: {output}")


if __name__ == "__main__":
    main()
