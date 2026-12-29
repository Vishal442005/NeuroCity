# Dataset Inventory & Reproduction Sources

Large raw archives are excluded from Git tracking because `cifar-100-python.tar.gz` (162 MB) exceeds GitHub's 100 MB per-file limit. The compact extracted router weights (`data/olmoe_gates/olmoe_1b_7b_routers.pt`, 3.1 MB) **are** tracked directly in this repository.

| Dataset / Artifact | Local File | Disk Size | Official Open Source |
|---|---|---|---|
| `OLMoE-1B-7B` routers (L0–L5) | `data/olmoe_gates/olmoe_1b_7b_routers.pt` *(tracked)* | 3.15 MB | `allenai/OLMoE-1B-7B-0924` (Hugging Face) |
| `CLINC150` | `data/clinc150.json` | 2.50 MB | https://github.com/clinc/oos-eval |
| `20 Newsgroups` | auto-fetched via `scikit-learn` | ~15 MB | `sklearn.datasets.fetch_20newsgroups` |
| `KMNIST` | `data/kmnist_{tr,te}_{img,lbl}.gz` | 21.25 MB | https://github.com/rois-codh/kmnist |
| `Fashion-MNIST` | `data/fmnist_{tr,te}_{img,lbl}.gz` | 30.88 MB | https://github.com/zalandoresearch/fashion-mnist |
| `UCI HAR` | `data/uci_har.zip` | 61.01 MB | UCI Machine Learning Repository (#240) |
| `MHEALTH` | `data/mhealth.zip` | 75.57 MB | UCI Machine Learning Repository (#319) |
| `CIFAR-100` | `data/cifar-100-python.tar.gz` | 169 MB | https://www.cs.toronto.edu/~kriz/cifar.html |
| `WikiText-2` *(Colab T4 eval)* | auto-fetched via `datasets` | ~4 MB | `Salesforce/wikitext` (`wikitext-2-raw-v1`) |

Grand total on disk when all archives are present: **355 MB**.
