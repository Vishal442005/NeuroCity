#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH=.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "[1/9] Running 15 formal theory, multi-cap & certificate unit tests..."
pytest -v tests/

echo "[2/9] Running Suite 0 (NeuroCity-Syn v3 + S^3 Theorem 1 verification)..."
python3 -u experiments/run_suite0.py

echo "[3/9] Running 8-scenario comprehensive ablation study (A-H)..."
python3 -u experiments/run_ablations.py

echo "[4/9] Running compact real-world suites (<=76 MB/dataset)..."
python3 -u experiments/run_20news.py
python3 -u experiments/run_real_suites.py

echo "[5/9] Running Phase 6 controls, crossover, prior-aware CLINC150, MHEALTH sensor gate & raw 1D-CNN..."
python3 -u experiments/run_phase6_theory_and_controls.py

echo "[6/9] Running Phase 7 surgical repeller patching, certified radius, raw 2D-CNN & co-activation..."
python3 -u experiments/run_phase7_novelty.py

echo "[7/9] Running Phase 8 sequential real-OOD patching vs EWC/Replay & Theorem 4 local certificate..."
python3 -u experiments/run_phase8_perfection.py

echo "[8/9] Running Phase 9 scale-up (OLMoE-1B-7B real routers + CIFAR-100 20-City RGB 2D-CNN)..."
python3 -u experiments/run_phase9_scale.py

echo "[9/9] Running Phase 10 multi-cap Pareto frontiers, post-patch cert (K=0..16) & bimodal OLMoE surgery..."
python3 -u experiments/run_phase10_perfection.py

echo "Regenerating figures..."
python3 experiments/make_figures.py
python3 experiments/make_final_figures.py
echo "Done! All results stored in results/ and submission/."
