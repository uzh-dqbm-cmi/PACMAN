from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import yaml

from .ggs.ggs import BaseCNN, encode


class CnnOracle:
    def __init__(
        self,
        root: Path,
        protein: str,
        bounds: tuple[float, float],
        batch_size: int = 256,
    ):
        directory = root / "data" / "oracles" / protein
        config = yaml.safe_load((directory / "config.yaml").read_text())
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = BaseCNN(**config["model"]["predictor"])
        checkpoint = torch.load(directory / "cnn_oracle.ckpt", map_location=self.device, weights_only=True)
        prefix = "predictor."
        state = {
            key[len(prefix) :]: value
            for key, value in checkpoint["state_dict"].items()
            if key.startswith(prefix)
        }
        model.load_state_dict(state)
        self.model = model.to(self.device).eval()
        self.low, self.high = bounds
        self.batch_size = batch_size

    @torch.inference_mode()
    def score(self, sequences: tuple[str, ...] | list[str]) -> np.ndarray:
        if not sequences:
            return np.empty(0, dtype=np.float32)
        tokens = encode(list(sequences)).to(self.device)
        raw = torch.cat(
            [self.model(batch).detach().cpu() for batch in torch.split(tokens, self.batch_size)]
        ).numpy()
        return ((raw - self.low) / (self.high - self.low)).astype(np.float32)
