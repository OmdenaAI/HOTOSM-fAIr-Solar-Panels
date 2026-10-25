# Dataset similarity to OAM: findings for confirmation

**Notebook:** `Dataset_similarity_comparison.ipynb` (table and charts in `outputs/dataset_similarity/`)
**Question:** which datasets are similar enough to OAM to combine with it later (guidance: similar panel size, avoid small-panel noise)?

## Setup
- **OAM reference:** HOT's `hotosm/fAIr-guru-td-solar` (Freetown, OAM zoom 21, about 0.074 m/px, boxes).
- **Candidates:** KakumaAerial, Jiang PV01 and PV03, Queens NYC, PV4GER, BDAPPV (IGN only), Bradbury.
- **Metrics:** GSD, object size in m² (bounding box, since the detector trains on boxes), share of small objects (under 10 m²), image look.
- **Sizes of the samples:** Freetown, Kakuma and BDAPPV are capped samples; PV01 has 45 images, PV03 12. These are first-pass numbers, not final.

## Results

| Dataset | GSD (m) | Median object | Under 10 m² | Verdict |
|---|---|---|---|---|
| OAM Freetown (reference) | 0.074 | 12.7 m² | 41% | reference |
| Jiang PV01 | 0.10 | 20 m² | 29% | similar |
| Queens NYC | 0.152 | 24 m² | 15% | partial, review |
| BDAPPV IGN | 0.20 | 34 m² | 4% | different |
| PV4GER | 0.10 | 55 m² | 6% | different |
| Bradbury | 0.30 | 50 m² | 9% | different (also outside the OAM GSD range) |
| KakumaAerial | 0.05 | 0.9 m² | 97% | different, but see below |
| Jiang PV03 | 0.30 | 8,366 m² | n/a | exclude (huge solar farms) |

## Conclusions
1. **Closest on size: PV01.** Queens is partly similar. Both are rooftop datasets.
2. **Exclude PV03.** Its ground-mounted farms are far bigger than a 256 px chip.
3. **Bradbury, PV4GER and BDAPPV have larger objects than OAM** (few small panels). They are not noise sources, but the size mix differs. Bradbury is also coarser (0.30 m).
4. **Kakuma is the closest in appearance** (OAM imagery, small rooftop panels in Africa), but it labels each panel separately, while Freetown draws one box per group. That is a labelling difference, not a scene difference.
5. **Label granularity differs across all datasets** (array, panel, mask component, box), so a common rule is needed before combining.

## Not covered
- DeepSolar (Roboflow) and OpenStat Madagascar need an account, so they were not downloaded. PV08 is 0.8 m/px, too coarse.
- Freetown is one city, so this says nothing about other regions.
- Thresholds (10 m² for "small", size distance 0.35, small-share tolerance 15 points) are my starting guesses. PV4GER and BDAPPV sit near the limits and could flip.

## Decisions needed
1. Is Freetown (`hotosm/fAIr-guru-td-solar`) the OAM data the reviewer means? Does Kakuma count as OAM too?
2. Which datasets go into the first combined set? Proposal: PV01 and Queens, plus Kakuma if we agree on the labelling.
3. Kakuma labelling: merge adjacent panels into array-level objects to match Freetown, or keep panel-level? (The reviewer warned that blob settings and dilation don't fix small-panel noise.)
4. Do we agree on the thresholds above?
5. Do we need DeepSolar and Madagascar badly enough to get accounts?

## Next step once confirmed
Start preprocessing: fAIr-style 256 px chips, one class, harmonised labels, spatial split, and a manifest file. Then Stage 0 (OAM-only baseline with layer-freezing comparison), and combination only after that.
