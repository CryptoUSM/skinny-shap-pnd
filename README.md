# skinny-shap-pnd
Code and notebooks for the SHAP localisation and partial neural distinguisher (PND) experiments on SKINNY-64-64 reported in Chapter 5 of a PhD thesis (USM, 2026).

## Folders and what they reproduce

| Folder | Thesis section | Tables / figures |
|---|---|---|
| `5_3_shap_analysis` | 5.3 SHAP analysis | Table 5.5, Figures 5.3 to 5.5 |
| `5_4_partial_neural_distinguisher` | 5.4.1, 5.4.2 flat PND and multi-pair | Tables 5.6 and 5.7 |
| `5_4_3_tensor_reshape` | 5.4.3, 5.4.4 3D tensor shapes and final PND | Tables 5.8, 5.9 and 5.11 |

All experiments use 7-round SKINNY-64-64, input difference `(0, 0, 0, 0x000F)`, and the top 3 SHAP cells R0C2, R1C3 and R3C2 (`trunc` with three active cells). Training follows Gohr (2019): Adam, MSE loss, batch size 5000, cyclic learning rate from 0.002 to 0.0001 over 10 epochs, L2 regularisation 10^-5, depth 10.

### Data sizes

`N_TRAIN` and `N_EVAL` are set at the top of each `train_nets.py`.

| Results | `N_TRAIN` | `N_EVAL` |
|---|---|---|
| Tables 5.6, 5.7, 5.8, 5.9 | 10^6 (default) | 10^5 (default) |
| Table 5.11 (final PND) | 10^7 | 10^6 |

### Tensor shapes (`5_4_3_tensor_reshape`)

`make_resnet` and `train_distinguisher` take `shape=`, one of the keys of `SHAPES` in `train_nets.py`. Names use m pairs and n active cells; the thesis names are for n = 3.

| `shape=` | Base Reshape | Permute | Thesis name (m = 3) | Table |
|---|---|---|---|---|
| `'(m,2,4n)'` | (m, 2, 4n) | (1, 2, 3) | (3,2,12) | 5.8 |
| `'(2,4n,m)'` | (m, 2, 4n) | (2, 3, 1) | (2,12,3) | 5.8 |
| `'(4n,m,2)'` | (m, 2, 4n) | (3, 1, 2) | (12,3,2) | 5.8 |
| `'(m,2n,4)'` | (m, 2n, 4) | (1, 2, 3) | (3,6,4) | 5.9 |
| `'(2n,4,m)'` | (m, 2n, 4) | (2, 3, 1) | (6,4,3) | 5.9 |
| `'(4,m,2n)'` (default) | (m, 2n, 4) | (3, 1, 2) | (4,3,6); final PND (4,1,6) | 5.9, 5.11 |
| `'(m,4,2n)'` | (m, 2n, 4) | (1, 3, 2) | (3,4,6); final PND (1,4,6) | 5.9, 5.11 |
| `'(4,2n,m)'` | (m, 2n, 4) | (3, 2, 1) | (4,6,3) | 5.9 |
| `'(2n,m,4)'` | (m, 2n, 4) | (2, 1, 3) | (6,3,4) | 5.9 |

Input order: the flat model (`5_4_partial_neural_distinguisher`) uses `reorganize()` to arrange the input as [C1 .. Cm | C1' .. Cm'], so that each pair's C and C' line up as the two channels. The 3D model (`5_4_3_tensor_reshape`) does not reorganize: its Reshape expects the per-pair order [C1 C1' | C2 C2' | ...].

## Corrections (December 2026)

**Bug.** In `train_distinguisher`, the multi-pair loop drew new labels on every pass and kept only the last pass's labels. For m >= 2, only the last pair in each sample matched its label; the other pairs were generated under unrelated labels. Single-pair results (m = 1) were not affected: Tables 5.5, 5.6 and 5.11 are unchanged.

**Fix.** Labels are now drawn once per sample and shared by all m pairs (`Y=` argument to `make_train_data` and `real_differences_data` in `SKINNY.py`). Also in this update: `reorganize()` is enabled for the flat multi-pair model, the tensor shapes are selectable with `shape=`, the data sizes are settings, and a typo in the final print line (`np,max` to `np.max`) is fixed.

Each affected experiment was first re-run with the original code to confirm it reproduced the thesis, then re-run with the fix.

**Table 5.7 (flat model, multi-pair; five runs each, mean ± standard deviation)**

| Model | Thesis | Corrected | Training time vs PND-1 |
|---|---|---|---|
| PND-1 | 0.6387 | 0.6374 ± 0.0008 | 1× (thesis 1.0×) |
| PND-2 | 0.6334 | 0.7101 ± 0.0015 | 1.89× (thesis 1.97×) |
| PND-3 | 0.6341 | 0.7680 ± 0.0021 | 4.49× (thesis 5.08×) |

With corrected labels, extra pairs do improve accuracy. Combining the single-pair PND's scores over m pairs (adding log-odds, as in Gohr, Leander and Neumann, 2022) gives 0.7179 for two pairs and 0.7717 for three, with no extra training. The final design therefore remains a single-pair PND.

**Table 5.9 (3D shapes, m = 3)**

| Shape | Thesis | Corrected |
|---|---|---|
| (4,3,6) | 0.8074 | 0.9626 ± 0.0107 (five runs) |
| (3,4,6) | 0.8069 | 0.9586 ± 0.0249 (five runs) |
| (3,6,4) | 0.5043 | 0.5035 |
| (6,4,3) | 0.5022 | 0.5027 |
| (4,6,3) | 0.5027 | 0.5057 |
| (6,3,4) | 0.5028 | 0.5022 |

**Table 5.8 (3D shapes, m = 3; one run each): unchanged**

| Shape | Thesis | Corrected |
|---|---|---|
| (3,2,12) | 0.5029 | 0.5019 |
| (2,12,3) | 0.5020 | 0.5019 |
| (12,3,2) | 0.6371 | 0.6338 |

With the original code, the reproduction run for (12,3,2) did not learn: 0.5024 and 0.5047 in two runs with different seeds, against 0.6371 in the thesis. With labels on only one of the three pairs, this setup does not train reliably. The corrected run trains normally and matches the thesis, so the conclusions drawn from Table 5.8 stand.
