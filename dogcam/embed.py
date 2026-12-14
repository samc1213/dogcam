"""DINOv2 embeddings for dog crops."""
from __future__ import annotations

import numpy as np
from PIL import Image


class Embedder:
    def __init__(self, model_name: str = "facebook/dinov2-small"):
        import torch
        from transformers import AutoImageProcessor, AutoModel
        self.torch = torch
        self.proc = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).eval()

    def __call__(self, imgs: list[Image.Image], batch: int = 32) -> np.ndarray:
        out = []
        with self.torch.no_grad():
            for i in range(0, len(imgs), batch):
                chunk = [im.convert("RGB") for im in imgs[i:i + batch]]
                h = self.model(**self.proc(images=chunk, return_tensors="pt")).last_hidden_state
                # CLS token + mean of patch tokens: CLS alone under-weights fine markings.
                v = self.torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1)
                out.append(self.torch.nn.functional.normalize(v, dim=1).numpy())
        return np.concatenate(out) if out else np.zeros((0, 0), np.float32)
