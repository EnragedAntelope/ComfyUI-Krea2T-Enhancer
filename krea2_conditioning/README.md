# Krea2 — Virtual Image Conditioning

A Krea2 text-to-image CONDITIONING encoder that processes a configurable solid-color RGB canvas through Qwen3-VL's native vision pathway alongside the prompt. The native 12 hidden-state taps feed Krea2 TextFusion.

## Connections

- **Inputs:** Krea2 `CLIP`, `prompt`, and virtual-image/attention controls.
- **Outputs:** `CONDITIONING`, `virtual_image_report` (`STRING`).
- **Usage:** The CONDITIONING output connects to the regular positive-conditioning input. No diffusion `MODEL` socket is used.

## Virtual-image configuration

| Control | Default | Description |
|---|---:|---|
| `virtual_image_influence` | 1.0 | Selected-group visual-token priority. Zero excludes the virtual-image token rows. |
| `virtual_context_influence` | 1.0 | Context-group priority relative to the selected group. Selected/context groups are deterministic nonsemantic 32-pixel patch partitions. |
| `virtual_image_width` | 0 | Exact RGB canvas width in pixels. Zero enables automatic sizing from prompt length. |
| `virtual_image_height` | 0 | Exact RGB canvas height in pixels. Zero enables automatic sizing from prompt length. |
| `virtual_image_color` | #808080 | Uniform 24-bit RGB canvas color selected through ComfyUI's color picker. |
| `attention_layer_start` | 1 | First Qwen language layer receiving the virtual-token priority bias (1-based). |
| `attention_layer_end` | 35 | Last Qwen language layer receiving the virtual-token priority bias. |
| `diffusion_priority_blocks` | 8 | Number of initial Krea2 joint-attention blocks receiving visual-token bias; zero disables this component. |
| `diffusion_priority_strength` | 1.0 | Visual-token attention multiplier in those diffusion blocks; zero disables this component. |

The virtual-image canvas is uniform RGB, with no written prompt characters or texture. Both dimensions are assigned at canvas construction. Explicit dimensions are not resized by the node, although Qwen3-VL applies native internal image preprocessing. Alpha transparency is not supported by the three-channel RGB vision path. The context partition is unrelated to semantic image foreground or background.

## Inline phrase weighting

The prompt accepts `(phrase:weight)` emphasis, for example:

```text
a cyclist in a (red jacket:1.6) on a (rainy street:0.7)
```

Phrase weighting applies an additive `log(weight)` attention-score bias to the matching text keys in the joint diffusion attention pathway. It operates through conditioning-scoped hooks, independently of virtual-image controls and without modifying MODEL/LoRA routing.

## Diagnostics and verification

The `virtual_image_report` output details the selected RGB color, canvas dimensions, retained visual rows, layer ranges, and phrase-weight mapping. Synthetic CPU tests cover exact canvas dimensions, color channel values, virtual-token selection and phrase alignment. Quality and prompt adherence depend on the actual Krea2 checkpoint and sampler configuration.
