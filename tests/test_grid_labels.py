"""Grid labels use the original spec even when the backend resolves it to another name."""

from featlens import extractor, grid

IMG = "examples/images/cat.jpg"
TINY = "vit_tiny_patch16_224"


def test_distinguish_checkpoint_labels(monkeypatch, tmp_path):
    specs = [
        "timm:vit_base_patch16_224.augreg_in21k",
        "timm:vit_base_patch16_224.augreg_in21k_ft_in1k",
        "timm:vit_tiny_patch16_224",
    ]
    # Exercise the real renderer with tiny random weights for all three specs.
    load = extractor.load_spec
    monkeypatch.setattr(extractor, "load_spec", lambda spec, **kw: load(TINY, **kw))
    data = grid(
        specs,
        IMG,
        layers=[-1],
        pretrained=False,
        device="cpu",
        out=tmp_path / "checkpoints.png",
        return_data=True,
    )
    first, second, third = data["row_labels"]
    assert first != second
    assert "augreg_in21k" in first
    assert "augreg_in21k_ft_in1k" in second
    assert third == TINY


def test_keep_explicit_labels(tmp_path):
    labels = ["VGGT L/14", "DINOv2 v2.1"]
    data = grid(
        [(label, TINY) for label in labels],
        IMG,
        layers=[-1],
        pretrained=False,
        device="cpu",
        out=tmp_path / "explicit.png",
        return_data=True,
    )
    assert data["row_labels"] == labels
