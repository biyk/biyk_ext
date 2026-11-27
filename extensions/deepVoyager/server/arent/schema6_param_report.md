# Schema 6 — Param Breakdown Report

## Configuration
- `hidden = 256`, `head = 64`, `schema = 6`
- `dims_for(6)`: state=10228, flat_state=427, grid_flat=9801 (33×33), conv_out=1024

## Layers Breakdown

| Layer | Formula | Count |
|-------|---------|------:|
| conv1 (8 ch × 9 in × 4×4 k) | 8·9·4·4 | 1152 |
| conv1 bias | 8 | 8 |
| conv2 (16 ch × 8 in × 4×4 k) | 16·8·4·4 | 2048 |
| conv2 bias | 16 | 16 |
| trunk1 W | 256 × (427 + 1024) | 353 664 |
| trunk1 b | 256 | 256 |
| trunk2 W | 64 × 256 | 16 384 |
| trunk2 b | 64 | 64 |
| valueW | 64 | 64 |
| valueB | 1 | 1 |
| head[cells] W | 64 × (64 + 23) | 5 568 |
| head[cells] b | 64 | 64 |
| head[cells] U | 64 | 64 |
| head[cells] UB | 1 | 1 |
| head[targets] W | 64 × (64 + 25) | 5 696 |
| head[targets] b | 64 | 64 |
| head[targets] U | 64 | 64 |
| head[targets] UB | 1 | 1 |
| head[weapons] W | 64 × (64 + 14) | 5 056 |
| head[weapons] b | 64 | 64 |
| head[weapons] U | 64 | 64 |
| head[weapons] UB | 1 | 1 |
| head[maneuvers] W | 64 × (64 + 5) | 4 416 |
| head[maneuvers] b | 64 | 64 |
| head[maneuvers] U | 64 | 64 |
| head[maneuvers] UB | 1 | 1 |
| **TOTAL** | | **412 637** |

## Checkpoint Size
Raw float32 JSON (~4× per param): ~1.6 MB uncompressed text.
Compressed ZIP on disk: typically 400–600 KB depending on entropy.

## Why 412k vs §6.3 estimate of 1–3M
§6.3 stated "~1–3 млн параметров" as a rough target. Actual design used:
- Only **2 conv layers** (not 2–3); each kernel is 4×4 s=2 p=1, producing moderate depth.
- `hidden=256`, `head=64` — modest sizes; even `hidden=512/head=128` would stay under 1M.
- The bulk (≈85 %) is trunk1 (`flat+conv → hidden`), dominated by the 1451-dimensional input.

The network fits comfortably inside training budget; no overfitting risk from size alone.
