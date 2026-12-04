| Start | val AP50 | val F1 | test AP50 | test F1 | test FP boxes |
|---|---|---|---|---|---|
| RF-DETR-S client checkpoint, zero-shot | 0.620 (0.575 to 0.696) | 0.610 (0.547 to 0.653) | 0.641 (0.589 to 0.696) | 0.541 (0.474 to 0.659) | 1.3 |
| RF-DETR-S hard-negative fine-tune, zero-shot | 0.530 (0.440 to 0.645) | 0.532 (0.460 to 0.612) | 0.533 (0.461 to 0.608) | 0.473 (0.434 to 0.542) | 0.7 |
| RF-DETR-N 384, zero-shot | 0.767 (0.629 to 0.880) | 0.761 (0.607 to 0.842) | 0.753 (0.640 to 0.823) | 0.705 (0.617 to 0.795) | 0.3 |
| RF-DETR-S hard-negative fine-tune, 10 epochs on the split | 0.973 (0.959 to 0.982) | 0.951 (0.938 to 0.968) | 0.949 (0.911 to 0.987) | 0.911 (0.876 to 0.933) | 0.3 |
| RF-DETR-N 384, 10 epochs on the split | 0.969 (0.951 to 1.000) | 0.962 (0.918 to 1.000) | 0.947 (0.925 to 0.975) | 0.925 (0.897 to 0.941) | 0.3 |
| RF-DETR-S from the COCO base, client recipe on the split | 0.996 (0.988 to 1.000) | 0.976 (0.959 to 1.000) | 0.970 (0.927 to 0.992) | 0.925 (0.881 to 0.955) | 0.3 |

| Start | split | conf | val AP50 | val F1 | test AP50 | test F1 | test FP boxes |
|---|---|---|---|---|---|---|---|
| RF-DETR-S client checkpoint, zero-shot | s0 | 0.05 | 0.696 | 0.653 | 0.589 | 0.474 | 3 |
| RF-DETR-S client checkpoint, zero-shot | s1 | 0.25 | 0.588 | 0.547 | 0.638 | 0.491 | 0 |
| RF-DETR-S client checkpoint, zero-shot | s2 | 0.2 | 0.575 | 0.629 | 0.696 | 0.659 | 1 |
| RF-DETR-S hard-negative fine-tune, zero-shot | s0 | 0.05 | 0.645 | 0.612 | 0.530 | 0.434 | 1 |
| RF-DETR-S hard-negative fine-tune, zero-shot | s1 | 0.15 | 0.505 | 0.460 | 0.461 | 0.444 | 1 |
| RF-DETR-S hard-negative fine-tune, zero-shot | s2 | 0.1 | 0.440 | 0.524 | 0.608 | 0.542 | 0 |
| RF-DETR-N 384, zero-shot | s0 | 0.25 | 0.880 | 0.842 | 0.640 | 0.617 | 1 |
| RF-DETR-N 384, zero-shot | s1 | 0.25 | 0.629 | 0.607 | 0.823 | 0.795 | 0 |
| RF-DETR-N 384, zero-shot | s2 | 0.3 | 0.793 | 0.833 | 0.797 | 0.703 | 0 |
| RF-DETR-S hard-negative fine-tune, 10 epochs on the split | s0 | 0.3 | 0.959 | 0.947 | 0.911 | 0.876 | 1 |
| RF-DETR-S hard-negative fine-tune, 10 epochs on the split | s1 | 0.6 | 0.982 | 0.938 | 0.949 | 0.923 | 0 |
| RF-DETR-S hard-negative fine-tune, 10 epochs on the split | s2 | 0.7 | 0.978 | 0.968 | 0.987 | 0.933 | 0 |
| RF-DETR-N 384, 10 epochs on the split | s0 | 0.4 | 1.000 | 1.000 | 0.942 | 0.897 | 1 |
| RF-DETR-N 384, 10 epochs on the split | s1 | 0.6 | 0.955 | 0.918 | 0.925 | 0.941 | 0 |
| RF-DETR-N 384, 10 epochs on the split | s2 | 0.3 | 0.951 | 0.968 | 0.975 | 0.938 | 0 |
| RF-DETR-S from the COCO base, client recipe on the split | s0 | 0.15 | 1.000 | 1.000 | 0.927 | 0.881 | 1 |
| RF-DETR-S from the COCO base, client recipe on the split | s1 | 0.7 | 0.988 | 0.959 | 0.990 | 0.955 | 0 |
| RF-DETR-S from the COCO base, client recipe on the split | s2 | 0.3 | 1.000 | 0.970 | 0.992 | 0.940 | 0 |

| Split | training tiles (with panels, boxes) | validation tiles | test tiles | test tiles with panels | test boxes |
|---|---|---|---|---|---|
| s0 | 158 (112, 122) | 45 | 66 | 35 | 40 |
| s1 | 152 (83, 96) | 64 | 53 | 34 | 35 |
| s2 | 166 (111, 125) | 33 | 70 | 36 | 39 |
