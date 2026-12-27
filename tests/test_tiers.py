"""Validate published tier snapshots without downloading model weights."""
import json
from unittest.mock import patch

import pytest

from pjit_mlx import pipeline


def test_cached_legacy_tier(tmp_path):
    with patch.object(pipeline, "_snapshot", return_value=tmp_path):
        assert pipeline.tier_paths("bf16") == (tmp_path / "dit", tmp_path / "text_encoder")


@pytest.mark.parametrize("tier", ["8bit", "bf16"])
def test_tier_snapshot(tier, tmp_path):
    q = {"bits": 8, "group_size": 64} if tier == "8bit" else None
    spec = {"format": "pjit-mlx", "version": 1, "tier": tier, "components": {}, "text_layers": [7, 15, 27]}
    for name in ("dit", "text_encoder"):
        folder = tmp_path / name
        folder.mkdir()
        info = {"quantization": q, "layers": spec["text_layers"]}
        (folder / "config.json").write_text(json.dumps({"pjit_mlx": info}))
        (folder / "model.safetensors").touch()
        spec["components"][name] = {"config": f"{name}/config.json", "weights": f"{name}/model.safetensors",
                                    "quantization": q}
    embedding = "text_encoder/embed_tokens.safetensors"
    spec["components"]["text_encoder"]["embedding"] = embedding
    (tmp_path / embedding).touch()
    (tmp_path / "config.json").write_text(json.dumps(spec))
    with patch.object(pipeline, "_snapshot", return_value=tmp_path) as snapshot:
        assert pipeline.tier_paths(tier) == (tmp_path / "dit", tmp_path / "text_encoder")
        snapshot.assert_called_once_with(pipeline.TIERS[tier], ["config.json", "dit/*", "text_encoder/*"])
        with pytest.raises(ValueError, match="tier manifest"):
            pipeline.tier_paths("bf16" if tier == "8bit" else "8bit")
        (tmp_path / embedding).unlink()
        with pytest.raises(FileNotFoundError, match="embedding"):
            pipeline.tier_paths(tier)
