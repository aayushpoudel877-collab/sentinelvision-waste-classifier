from pathlib import Path

import torch
import yaml
from PIL import Image

from sentinel_vision.train import run


def test_training_finishes_and_saves_a_model(tmp_path, monkeypatch):
    cfg = yaml.safe_load(Path("configs/config.yaml").read_text(encoding="utf-8"))
    cfg |= {"pretrained": False, "num_classes": 2, "image_size": 64, "batch_size": 4, "epochs": 1, "num_workers": 0, "checkpoint": "model.pt"}
    for split in ("train", "val"):
        for name, grey in (("dark", 0), ("light", 255)):
            folder = tmp_path / "data/processed" / split / name
            folder.mkdir(parents=True)
            for i in range(4):
                Image.new("RGB", (64, 64), (grey,) * 3).save(folder / f"{i}.png")
    monkeypatch.chdir(tmp_path)
    run(cfg)
    assert torch.load("model.pt")["classes"] == ["dark", "light"]
