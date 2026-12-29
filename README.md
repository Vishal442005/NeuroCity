# NeuroCity: Exact Spherical-Cap Locality for Zero-Forgetting Surgical Patching, Certified Routing Robustness, and Health-Aware Hierarchical Neural Meshes

Reproducible PyTorch implementation and experimental archive for **NeuroCity** — featuring **Nonlinear Signed Attractor–Repeller (NSAR)** routing, **single & multi-cap exact zero-collateral surgical patching (Theorems 2 & 5)**, **global & patch-invariant local certified routing-hijack robustness radii (Theorems 3 & 4, Proposition 2)**, **bounded zero-conflict prior-aware auxiliary-loss-free balancing (Proposition 3)**, and **dual-layer health-aware governance** (BMU/MMU + input-level `SensorHealthGate`).

- **Live GPU Notebook (`OLMoE-1B-7B` on Tesla T4):** [`notebooks/olmoe_e2e_surgery.ipynb`](notebooks/olmoe_e2e_surgery.ipynb)
- **Live T4 Raw Output:** [`results/olmoe_e2e_live_t4.json`](results/olmoe_e2e_live_t4.json)
- **Dataset Sources:** [`data/README.md`](data/README.md) (extracted `OLMoE-1B-7B` L0–L5 router matrices included directly at `data/olmoe_gates/olmoe_1b_7b_routers.pt`, 3.1 MB)

## Headline Verified Results

| Experiment | Verified Outcome |
| :--- | :--- |
| **Live End-to-End `OLMoE-1B-7B` (Tesla T4, L0–L5)** | 6 layers patched simultaneously, **0 weight edits**, `WikiText-2` `10.3670 → 10.3678` (`ΔPPL = +0.0008`, 0.008%), `0.00%` clean flips on every layer, trigger Top-1/Top-8 reduced `20.0–58.7% / 78.8–96.2% → 0.0–1.25% / 0.0–15.0%` (unfused Python hook: `+26.6%` overhead). |
| **Extracted `OLMoE-1B-7B` Routers (6 layers, `64×2048`)** | `100%/100% → 0%/0%` Top-1/Top-8 hijack, `0.00%` clean flips & `0.00%` logits touched, `0.69–1.41 ms`, `1.56%` overhead — vs. weight FT leaving `100%` Top-8 hijacked, flipping `23.78–60.44%`, `13–29×` slower. |
| **Multi-Cap Surgical Patching (Theorems 2 & 5)** | Single-cluster: `99.0%` fix, `+0.00 pp` forgetting, `0.00%` touched, `0.49 ms`. Sequential real OOD: `3.1–50.5×` less forgetting than `Replay_10`, `36–149×` less than `EWC`. Matched-recall multi-cap (`K_sub=4`): `1.9–4.0×` less forgetting than `Replay_10` at 83–87% fix with zero stored data. |
| **Patch-Invariant Certification (Theorems 3 & 4)** | `0 / 31,200` spherical PGD violations across all evaluations; `1.73–4.57×` base local radius gains; after 16 sequential patches on `UCI HAR`, `R_loc` stays `98.5%` flat (`0.0782 → 0.0770`) while `R_glob` collapses `7.9×` (`13.62×` tighter). |
| **20-City `CIFAR-100` RGB 2D-CNN** | `+9.63 pp` `100×` spike survival vs `B7` (`26.47%` vs `16.84%`) & `+7.29 pp` vs `Softmax` (`19.18%`); `4.57×` tighter local certified radius (`R_glob=0.0107 → R_loc=0.0489`, `0` violations). |
| **4-Modality `NeuroCity-4C` Segregation** | `73.26%` CityAcc vs `43.01%` (`B7`), `42.95%` (`B6`), `34.92%` (`B4_HMoE`) — `+30.25 to +38.34 pp`, Holm `p < 1e-4`, `d_z = 7.25–10.15` (5/5 seeds). |
| **Encoder–Router Boundary (Scenario E)** | Linear `E_S` achieves `21×` lower cross-domain leakage (`3.5%` vs `74.6%`); wide nonlinear MLP `E_S` absorbs geometry internally. |
| **True Sparse Wall-Clock Crossover** | Break-even vs monolithic Dense at `d=384` (`1.00×`); `2.03×` faster than Dense at `d=640` (`0.74` vs `1.50 ms`, `7.4×` vs masked-dense, CPU `BS=1`, `20.2M` vs `10.3M` total params). |
| **Physical Sensor Failover (`MHEALTH`)** | `+46.0 pp` survival under `50×` chest-sensor spike (`40.4% → 86.4%`) and `+24.2 pp` under ankle-IMU disconnect (`60.1% → 84.3%`). |
| **Prior-Aware `CLINC150` Fix** | CityAcc recovered `79.08% → 86.20%`, Acc SD reduced `3.4×` vs `B7` (`±0.18%` vs `±0.62%`), `+15.8 pp` `100×` spike survival. |

## Quickstart

```bash
pip install -r requirements.txt
PYTHONPATH=. pytest -v tests/        # 15/15 formal theory, multi-cap & certificate tests (~1.4s)
bash reproduce_all.sh                # Regenerates all Phase 0–10 JSON results & PNG figures
```

## Repository Structure

```
neurocity/      # Core package: routers, advanced controls, patching, governance, mesh, losses, metrics, stats
tests/          # 15/15 formal numerical tests (Theorems 1-5, Propositions 1-3, multi-cap, failover, sparse==dense)
experiments/    # Reproducible experiment suites (Suite 0, Ablations A-H, Phases 6-10) & figure scripts
notebooks/      # Live Colab/Kaggle Tesla T4 notebook: olmoe_e2e_surgery.ipynb
results/        # Raw verified JSON archives, trained checkpoint, and PNG figures
data/           # Dataset manifest (README.md) + tracked OLMoE-1B-7B L0-L5 router tensor (3.1 MB)
```
