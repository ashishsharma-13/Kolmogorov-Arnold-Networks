# Phase 5 Verification Audit

Date: 2026-12-07 (repo local audit)
Scope: `results/phase5_parameter_matched/` and Phase 5 code/config/docs. No training rerun.

## Checklist

| # | Requirement | Status | Evidence / Notes |
|---|---|---|---|
| 1 | Phase 5 script exists and implements documented experiment | PASS | `scripts/run_phase5_parameter_matched.py` exists; loads YAML config, builds MLP/KAN via existing `models/`, uses `src/datasets.get_mnist_loaders` (54k/6k/10k seeded split), `src.train.fit` (Adam, CE, best-val checkpoint), `src.metrics.evaluate`/`inference_time`, `src.evaluate.classification_metrics`/`get_confusion_matrix`; saves per-run JSON/checkpoint/log, aggregate JSON+CSV, 8 plots, report; supports `--smoke` and `--analyse-existing`. |
| 2 | YAML contains documented architecture, training settings, seeds | PASS | `configs/phase5_parameter_matched.yaml`: seeds `[42,123,2026]`, MNIST, batch 64, epochs 5, Adam lr 0.001 wd 0.0001, device cuda, norm mean 0.1307/std 0.3081, MLP hidden 144/dropout 0.2, KAN hidden 16/grid 5/spline 3/SiLU, benchmark 10 warmup/50 timed. |
| 3 | MLP hidden dim is 144 and KAN config unchanged | PASS | Config shows MLP `hidden_dim: 144`; KAN `hidden_dim: 16, grid_size: 5, spline_order: 3` (matches baseline `configs/resnet_kan.yaml`). |
| 4 | Parameter counts calculated from actual model parameters | PASS | Script uses `sum(p.numel() for p in module.parameters() if p.requires_grad)` over actual instantiated models (`parameter_counts()`/`count_parameters`). Independent container check: MLP(144)=backbone 11,167,680 + head 75,322 = 11,243,002; KAN(16,5,3)=backbone 11,167,680 + head 75,194 = 11,242,874. KAN layer-0 breakdown: base_weight 8,192 + spline 65,536 + base_bias 16 = 73,744 (base + 8 spline coeffs per edge; no spline scaling param). |
| 5 | All six runs (3 seeds/model) completed successfully | PASS | Present: `mlp_seed{42,123,2026}.json` and `kan_seed{42,123,2026}.json` (6/6), matching checkpoints/logs. Each log ends with `completed test_accuracy=... test_loss=...`; JSONs contain full history/metrics/confusion matrix. |
| 6 | Per-run JSON metrics agree with the report | PASS | Spot-checked every per-seed table row (acc/loss/F1/train s/latency ms) against JSON: all match within displayed rounding (6/6 rows). Report aggregate values match `comparison.json`/recomputed means (see #7). |
| 7 | Aggregate stats/std/confidence intervals correctly calculated | PASS | Recomputed from per-run JSON (sample std, ddof=1; 95% CI half-width = 4.30265272975*std/sqrt(3), n=3): MLP acc mean 0.9877667 std 0.00100167 CI 0.00248827; KAN acc mean 0.9869667 std 0.00137961 CI 0.00342715; all reported aggregate metrics match `comparison.json` to floating-point precision. |
| 8 | Paired accuracy comparison uses corresponding seeds | PASS | Script computes `kan_seedX - mlp_seedX` over common seeds (`paired_differences_kan_minus_mlp`). Recomputed paired acc diff = -0.0008 (-0.0800 pp), std 0.00158745, CI half-width 0.00394345 (0.3943 pp), n=3 — matches report/comparison.json. |
| 9 | All eight reported plots exist and readable | PASS | 8 PNGs present in `results/phase5_parameter_matched/plots/`: `test_accuracy.png`, `test_loss.png`, `macro_f1.png`, `training_time.png`, `inference_latency.png`, `head_parameters.png`, `total_parameters.png`, `individual_seed_results.png`. All verified readable by PIL (`PNG`, expected sizes 1430x990 or 2200x1540). |
| 10 | Logs and checkpoints exist for completed runs | PASS | 6 logs + 6 checkpoints present for all seed/model combinations. Checkpoint byte sizes match JSON `checkpoint_size_bytes` for all 6 runs. |
| 11 | Smoke tests and forward/backward validation were performed | PASS (recorded) | Documented in report/README commands and session evidence: `smoke_test.py` passed in CUDA Docker (forward/backward for both models, KANLinear standalone grad). Phase 5 smoke runs executed for both models (`--smoke --seeds 42 --models mlp|kan`) before full run; full runs subsequently completed. Not rerun during this audit. |
| 12 | Report environment and reproduction commands are correct | PASS | Report states Python 3.11.12, PyTorch 2.7.0+cu128, CUDA 12.8, GPU `NVIDIA GeForce RTX 3050 Laptop GPU`, device `cuda` — consistent with recorded run environment. Commands/config/paths match existing files (`docker compose ...`, `configs/phase5_parameter_matched.yaml`, `scripts/run_phase5_parameter_matched.py`, `--analyse-existing`). |

## Discrepancies (report vs actual JSON/results)

| Item | Severity | Detail |
|---|---|---|
| Per-seed table separator formatting | Minor (fixed during audit) | `phase5_report.md` per-seed tables had a 5-column separator for a 6-column table. Numeric values were correct. Fixed in `scripts/run_phase5_parameter_matched.py` and report regenerated via `--analyse-existing` (no training rerun). |
| Checkpoint-size metric is torch.save file size | Note (not a numeric error) | `checkpoint_size_bytes` records the saved `.pt` file size (includes model state + history/epoch metadata); it is not a pure parameter-buffer byte count. Values are internally consistent (JSON matches actual file sizes). |
| Training-time variance | Note | Training time has high variance (e.g. seed 42 slower than 2026), reflected in large std/CI; report already warns timing is hardware/software dependent and uncertain. |
| `--analyse-existing` environment string | Minor note | Report regeneration reads current runtime environment; this audit regenerated in the same Docker image, so values remained consistent. No measured result values were changed. |

No missing/stale/incomplete result files detected for the 6 documented runs. No numerical result values were modified.

## Modified / Newly Created Files

Modified (tracked): `README.md`, `src/datasets/mnist.py`.
New (untracked): `configs/phase5_parameter_matched.yaml`, `scripts/run_phase5_parameter_matched.py`, `results/phase5_parameter_matched/` (metrics/logs/checkpoints/plots/reports, including this verification report).
Not modified: original baseline result/config files (`results/metrics/resnet_mlp.json`, `results/metrics/resnet_kan.json`, `results/metrics/comparison.json`, `configs/resnet_mlp.yaml`, `configs/resnet_kan.yaml`, baseline scripts).

## Baseline Preservation

CONFIRMED UNTOUCHED: `results/metrics/resnet_mlp.json` (resnet_mlp, 11,301,578, test_accuracy 0.9897), `results/metrics/resnet_kan.json` (resnet_kan, 11,242,874, test_accuracy 0.9886), and `results/metrics/comparison.json` remain in place and were not rewritten by Phase 5 (Phase 5 writes only under `results/phase5_parameter_matched/`).

## README Update

`README.md` was updated to document Phase 5 (config/runner, matched head sizes, protocol, measured 3-seed table, paired-difference caveat, reproduction commands, artifact locations) while preserving the original baseline section/commands/results. The README no longer states that parameter matching is inappropriate; it frames the baseline as the original comparison and Phase 5 as a controlled parameter-matched follow-up.

## Final Audit Verdict

PASS (with minor report-formatting issue fixed during audit; no numerical data fabricated or altered).
