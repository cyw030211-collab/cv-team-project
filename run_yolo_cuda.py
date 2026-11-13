"""Run the local YOLO installation with the CUDA-enabled base Python packages."""

import sys
from pathlib import Path

# CUDA PyTorch is already installed in the base interpreter; the venv has CPU PyTorch.
base_packages = Path(sys.base_prefix) / "Lib" / "site-packages"
sys.path.insert(0, str(base_packages))

# These imports must follow the base-package path override above.
import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402
from ultralytics.utils import ASSETS  # noqa: E402


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=str(ASSETS / "bus.jpg"))
    parser.add_argument("--model", default="yolo11n.pt")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the base Python installation.")
    print(f"PyTorch {torch.__version__} | GPU: {torch.cuda.get_device_name(0)}")
    model = YOLO(args.model)
    model.predict(
        source=args.source,
        device=0,
        save=True,
        project=str(Path(__file__).parent / "runs" / "detect"),
    )


if __name__ == "__main__":
    main()
