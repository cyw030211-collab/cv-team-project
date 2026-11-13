"""Verify image preprocessing and a CPU model forward pass without downloads."""

import json

import cv2
import numpy as np
import torch
from torchvision.models import resnet18


def check_environment() -> dict[str, object]:
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    rgb = cv2.cvtColor(cv2.resize(image, (224, 224)), cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().unsqueeze(0) / 255
    model = resnet18(weights=None).eval()
    with torch.inference_mode():
        prediction = model(tensor)
    if prediction.shape != (1, 1000) or not torch.isfinite(prediction).all():
        raise RuntimeError("Unexpected model output")
    return {
        "torch": torch.__version__,
        "opencv": cv2.__version__,
        "cuda_available": torch.cuda.is_available(),
        "output_shape": list(prediction.shape),
    }


if __name__ == "__main__":
    print(json.dumps(check_environment(), indent=2))
