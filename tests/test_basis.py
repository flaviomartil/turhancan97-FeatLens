"""PCA basis policies of FeatureGrid, in particular ``shared_per_layer`` (CPU, no downloads)."""

import importlib

import numpy as np
import pytest
import torch
import torch.nn as nn

from featlens import FeatureGrid
from featlens.adapters import custom_adapter

# The submodule, not the `featlens.grid()` function the package exports under the same name.
grid_module = importlib.import_module("featlens.grid")

IMAGE = "examples/images/cat.jpg"
SIZE = 32  # input pixels; a stride-8 conv gives a 4 x 4 feature grid


def _conv_model(name, width, seed=0):
    """A tiny deterministic 'backbone': one stride-8 conv, ``width`` channels."""
    torch.manual_seed(seed)
    conv = nn.Conv2d(3, width, kernel_size=8, stride=8)
    lm = custom_adapter.load(conv, patch_size=8, feature_fn=lambda m, x: m(x), name=name)
    return (name, lm)


def _render(models, basis):
    return FeatureGrid(
        models, layers=[0], img_size=SIZE, interpolation_size=SIZE, basis=basis, device="cpu"
    ).render(IMAGE, return_data=True)


def test_shared_per_layer_fits_one_basis_per_column_on_all_models(monkeypatch):
    calls = []
    real_fit = grid_module.fit_pca_stats

    def recording_fit(features, *args, **kwargs):
        calls.append(tuple(features.shape))
        return real_fit(features, *args, **kwargs)

    monkeypatch.setattr(grid_module, "fit_pca_stats", recording_fit)
    data = _render([_conv_model("a", 16, seed=0), _conv_model("b", 16, seed=1)], "shared_per_layer")

    # One fit for the single layer column, over both models' 4 x 4 patches.
    assert calls == [(2 * 4 * 4, 16)]
    assert data["tiles"].shape == (2, 1, SIZE, SIZE, 3)


def test_shared_per_layer_gives_identical_models_identical_colors():
    data = _render([_conv_model("a", 16, seed=0), _conv_model("b", 16, seed=0)], "shared_per_layer")
    np.testing.assert_allclose(data["tiles"][0], data["tiles"][1])


def test_shared_per_layer_rejects_models_of_different_width():
    with pytest.raises(ValueError, match="same feature dimension"):
        _render([_conv_model("narrow", 8), _conv_model("wide", 16)], "shared_per_layer")


def test_unknown_basis_lists_the_options():
    with pytest.raises(ValueError, match="shared_per_layer"):
        FeatureGrid([_conv_model("a", 8)], basis="shared_everything")
