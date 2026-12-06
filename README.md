# CAD vs Real – part presence check

**Problem 1 (working code):** `part_presence.py`, or the Colab notebook `CAD_part_presence.ipynb`.
**Problem 2 (architecture):** see the linked design doc.

## Run

```
pip install opencv-python numpy
python part_presence.py --cad data/FG_00.png --real data/BG_00_TestImage.png \
    --mask data/Mask_00_00.bmp --json data/0000.json --out results/test1
```

`--deep` adds a DINOv2 similarity signal (needs torch, GPU recommended).

## Outputs per photo

| File | Content |
|---|---|
| `1_present_cad_vs_real.jpg` | parts present, highlighted green on both CAD and real |
| `2_absent_in_real.jpg` | parts absent (red) / uncertain (amber) on both, with a name legend |
| `3_absent_closeups.jpg` | CAD crop next to real crop for every absent part |
| `report.csv` / `report.json` | per-part scores, offset (dx, dy), confidence, status |

Status values: `PRESENT`, `ABSENT`, `UNCERTAIN` (flag for review), `NOT_VISIBLE` (part is hidden in this CAD view, so it cannot be judged from this photo).

## Method

1. **Registration.** The real photo is warped into the CAD frame using ECC on gradient images, with a SIFT+RANSAC fallback. The sample data is already rendered from the photo's camera pose, so this step is only a refinement.
2. **Per part** (region taken from the stencil mask):
   - **Edge evidence:** the share of the part's CAD edges that have a clear gradient in the photo. The threshold adapts to the photo's local surface texture. The best local offset (±12 px) is searched first to allow for small registration errors.
   - **Coverage:** the same check split into 8 angular sectors, so a half-missing part fails.
   - **Shape:** prismatic parts (polygonal silhouette, such as hex heads) must show long straight edges in the photo. This is rotation-invariant, so a bolt head turned differently from the CAD still passes, but a defaced or missing head fails.
3. **Fusion:** a weighted score, with each signal also acting as a gate. A part is PRESENT only if its structure, coverage and shape all agree.

## Results on the sample photos (provisional mask, see note)

| Photo | Detected |
|---|---|
| BG_00 | all present |
| BG_00_TestImage | `large_washer_2`, `M10_nuts_2` ABSENT (top-right bolt + washer removed) |
| BG_00_TestImage2 | all present (top-right bolt was *moved*, not removed: a location defect for Problem 2) |
| BG_00_TestImage3 | `M10_nuts_1` ABSENT (top-left bolt head defaced) |

**Note:** `Mask_00_00.bmp` (48 MB) could not be fetched in the build environment, so these results use `PROVISIONAL_mask.png`, derived from the CAD render. It covers the 5 front bolts and washers and one inner bolt, with the stencil values from `0000.json`. The notebook downloads the real mask and runs on all 32 parts. Thresholds may need a small re-tune on the real mask.

## Repository layout

- `part_presence.py`: the pipeline (CLI + importable)
- `CAD_part_presence.ipynb`: Colab notebook that downloads the data from Drive and runs on all photos
- `data/0000.json`, `data/PROVISIONAL_mask.png`: part map and provisional mask (the input photos and the full mask are not committed because of their size; the notebook downloads them)
- `results/<photo>/`: outputs on the 4 sample photos
