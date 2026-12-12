# Usage

## Python

```python
import featlens as fl

# One model, scrub layers (shared PCA basis -> colors comparable across the row)
fl.visualize("dinov2_vitb14", "img.jpg", layers=[2, 5, 8, 11], out="row.png")

# Compare models at the final layer (per-tile basis)
fl.compare(["dino_vitb16", "mae_vitb16", "clip_large_openai"], "img.jpg", layer=-1, out="cmp.png")

# Full model x layer grid, overlaid on the image
fl.grid(["dino_vitb16", "dinov2_vitb14"], "img.jpg", layers=[2, 5, 8, 11], overlay=True, out="grid.png")
```

The three entry points are thin wrappers over [`FeatureGrid`](api.md): `visualize` is one row
(shared basis), `compare` is one column (per-tile basis), and `grid` is the full matrix.

### Which tiles share colors

With `method="pca"`, each color basis maps feature directions to RGB, so colors are only comparable
between tiles that share a basis. Choose with `basis=`:

| `basis` | One basis per | Colors comparable | Default for |
|---|---|---|---|
| `per_tile` | tile | within a tile only | `grid`, `compare` |
| `shared_per_model` | row (one model, all its layers) | across a model's layers | `visualize` |
| `shared_per_layer` | column (one layer, all models) | across models at the same layer | — |

`shared_per_layer` is for models that **share a feature space**: a fine-tuned model next to its
pretrained base, or checkpoints of one training run. There, the same color means the same feature
direction in both models, so you can see *where* training changed the representation:

```python
models = [("pretrained", "timm:vit_base_patch16_224.augreg_in21k"),
          ("fine-tuned", "timm:vit_base_patch16_224.augreg_in21k_ft_in1k")]
fl.grid(models, "cat.jpg", layers=[2, 5, 8, -1], basis="shared_per_layer", img_size=448)
```

![The same ViT-B/16 before and after fine-tuning, with per-tile and with shared colors](https://raw.githubusercontent.com/turhancan97/FeatLens/main/examples/basis_finetune.jpg)

With the default per-tile basis (top) every tile has its own colors, so the two models look
different at every layer. With a shared basis (bottom) layers 2, 5 and 8 are nearly identical and
only the last layer changed: fine-tuning mostly reshaped the top of the network.

Two caveats:

- The models must have the **same feature dimension**; otherwise FeatLens raises a clear error.
- **Independently trained** models (say DINO and MAE, both ViT-B/16) have the same width but
  unrelated feature spaces: dimension *i* of one has nothing to do with dimension *i* of the other.
  A shared basis is then dominated by whichever model's features spread most, and says little about
  either, so keep the default `per_tile` for them.

Beyond the default PCA→RGB, pass `method="cosine" | "kmeans" | "foreground"` for other views, and
`cache=True` to memoize extraction — see [Visualization methods](methods.md).

```python
fl.visualize("dino_vitb16", "img.jpg", layers=[2, 5, 8, 11], method="cosine", seed=(0.5, 0.5))
```

## CLI

```bash
featlens --models dino_vitb16 clip_large_openai --layers 2 5 8 11 \
    --images examples/images/cat.jpg --mode grid --out out/grid.png

featlens --config configs/example.yaml --images examples/images/cat.jpg --out out/grid.png

# Batch a folder (or glob): one figure per image into --out-dir
featlens --models dino_vitb16 --layers 2 5 8 11 --images photos/ --out-dir out/

# Video (filmstrip + GIF) over a clip/folder, and ViT attention-rollout
featlens --mode video --models dinov2_vitb14 --images clip.mp4 --n-frames 16 --out strip.png
featlens --mode attention --models dino_vitb16 --images cat.jpg --overlay --out attn.png
```

## Image size & resizing

Images are resized to a square **`img_size` × `img_size`** before the model (default **224**).
`img_size` must be divisible by the model's patch size (multiples of 16 for patch-16 models, 14
for patch-14). Larger sizes give a finer feature grid at more compute:

```python
fl.visualize("dinov2_vitb14", "img.jpg", layers=[2, 5, 8, 11], img_size=448)   # 32x32 grid
```

For **non-square images**, choose how aspect ratio is handled with `resize_mode`:

| `resize_mode` | behavior |
|---------------|----------|
| `squash` (default) | resize straight to `img_size²` — may distort |
| `crop` | resize shortest side to `img_size`, center-crop — aspect preserved |
| `pad` | resize longest side to `img_size`, pad to square — keeps the whole image |

```python
fl.grid([...], "wide.jpg", resize_mode="crop")
```

!!! tip
    `FeatureGrid(interpolation_size=…)` is separate — it only upscales the rendered tiles, not the
    model input.

## Layers

`layers=[2, 5, 8, 11]` selects **transformer block indices** (0-based, **negatives allowed**,
`-1` = last). The convention is uniform across backends — for HuggingFace models FeatLens maps
block `i` to `hidden_states[i+1]` (skipping the embedding output) for you.
