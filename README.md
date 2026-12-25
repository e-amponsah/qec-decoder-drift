# Calibration drift in learned quantum error-correction decoders

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25617774.svg)](https://doi.org/10.5281/zenodo.25617774)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)

Code for a benchmark of how surface-code decoders cope when a quantum processor's noise drifts away from the noise they were calibrated or trained on. It compares minimum-weight perfect matching (MWPM), frozen or recalibrated, with learned decoders (a graph neural network and a transformer). It does so in simulation, under seven controlled drift types at code distances 3 and 5, and on public Google surface-code hardware data.

In simulation, error rates are given relative to matching rebuilt with the true noise (1 = perfectly calibrated matching; lower is better). On hardware, where the true noise is unknown, they are given relative to matching recalibrated on each experiment. Every number below is produced by `scripts/paper_numbers.py` from the result files.

- **The type of drift matters more than its size.** One defective qubit makes frozen matching fail 2.02 times as often as calibrated matching at distance 3 (1.75 at distance 5). A uniform rise of all error rates to ×7 does not hurt it (0.99).
- **Recalibrating matching is cheap, except for new crosstalk.** About 4 × 10² to 3 × 10⁴ calibration shots recover 90% of the loss at distance 3, and 2 × 10⁴ to 6 × 10⁴ at distance 5. That is at most about one second of device time, in simulation and on Willow. New correlated errors are not recovered even after 10⁶ shots.
- **Learned decoders need training over a range of noise.** At distance 3, a GNN trained over a noise range beats frozen matching at all 42 drift points; trained at a single noise level, it ends at 1.23 under strong readout drift, against 1.15 for frozen matching. At distance 5, the single-level GNN beats frozen matching at 26 of 42 points, the noise-range GNN at 32–33 (three training runs) and a GNN trained over a wider range (×0.25–8) at 37.
- **The remaining risk is device-wide drift.** Noise-range GNNs still lose clearly to frozen matching when the whole device's noise rises beyond their training range. Widening the range cuts the loss at ×7 from 5.8% to 1.8%.
- **On Willow hardware** (distance 3, 10 rounds, 16 experiments over about 15 hours), a GNN fine-tuned once has 0.96 times the error of matching recalibrated on every experiment (95% interval 0.954–0.966). During a drift event it loses 2.3%, against 4.2% for matching calibrated once. Even re-fine-tuned on every experiment, the GNN has 6.2% higher error than recalibrated correlated matching.
- **On the reinforcement-learning-control data**, a matching decoder calibrated before the device's fine-tuning loses only 0.4%, and Google's AlphaQubit 2 has the lowest error (0.41 at distance 5 and 0.31 at distance 7).

## What the code does

- **Drift models.** Seven drift types on top of an SI1000-style circuit noise model, built with [Stim](https://github.com/quantumlib/Stim): global scaling, readout, one defective qubit, Z/X bias, spatial gradient, drift within a run, and new correlated (crosstalk) errors. A weight-shift metric puts all seven on one axis.
- **Matching** ([PyMatching](https://github.com/oscarhiggott/PyMatching)): frozen at the training noise; recalibrated from detection events only; rebuilt from the true noise (oracle); and correlated matching.
- **Learned decoders:** a GATv2 graph neural network on the detector graph, trained at one noise level, over a range of noise levels, or conditioned on noise features; and a transformer as an architecture check.
- **Recovery cost:** the calibration shots, and device time, needed to recover 90% of the accuracy lost to drift.
- **Hardware:** matching and a fine-tuned GNN on Google's public Willow and reinforcement-learning-control datasets, with paired significance tests on identical shots and a drift alarm from the decoder's own weight estimates.

## Repository layout

```
configs/        experiment configuration (base_config.yaml) and hardware profiles
src/circuits/   surface-code circuits, noise model and drift types
src/decoders/   MWPM (frozen, adaptive, oracle, correlated), GNN, transformer
src/training/   streamed training, noise conditioning, training protocol, resumable training
src/evaluation/ logical-error-rate estimation, drift sweeps, recovery curves
src/hardware/   loaders and decoders for public Google QEC data
scripts/        entry points for every experiment, number and figure
tests/          unit and regression tests (pytest)
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                        # optional: run the tests
```

Python 3.10 or later is recommended. Install PyTorch and PyTorch Geometric to match your CUDA version if you train on a GPU. The reported results used Stim 1.16.0, PyMatching 2.4.0, PyTorch 2.15.0 and PyTorch Geometric 2.8.1. Batch sizes and workers are set with `--profile`:

| Profile       | Use it for                                              |
| ------------- | ------------------------------------------------------- |
| `local_4gb` | a small local GPU                                       |
| `gpu_16gb`  | a 16 GB GPU; the settings used for the reported results |
| `colab_pro` | a Colab Pro GPU                                         |
| `cluster`   | a large GPU node                                        |

## Reproducing the study

Simulation outputs go to `results/si1000/` and hardware outputs to `results/hardware/`.

**1. Simulated test data under drift**

```bash
python scripts/generate_data.py --distance 3 --p_train 0.001
python scripts/generate_drift_data.py --distance 3 --drift all --profile gpu_16gb
```

**2. Train the learned decoders** (fresh Stim shots each epoch)

```bash
python scripts/train_all.py --distance 3 --decoders gnn --stream --noise fixed --tag fixed --profile gpu_16gb
python scripts/train_all.py --distance 3 --decoders gnn --stream --noise range --tag range --profile gpu_16gb
python scripts/train_all.py --distance 3 --conditioned --tag cond --profile gpu_16gb
```

Independent training runs add `--tag <name>_s1 --set experiment.seed=1 training.stream.seed=1`, and so on. At distance 5 the GNNs were trained for 60 epochs of 4 × 10⁶ shots with `--set gnn.max_epochs=60 gnn.patience=15 training.stream.shots_per_epoch=4000000`; the wider-range model adds `training.stream.range_high=8.0`.

**3. Drift sweeps, recovery cost and the calibration probe**

```bash
python scripts/run_structured_sweep.py --distance 3 --drift all --decoders gnn --tag range --profile gpu_16gb
python scripts/run_recovery_curve.py --distance 3 --drift all
python scripts/probe_gnn_calibration.py --distance 3 --tag cond
python scripts/summarize_seeds.py --distance 3 --profile gpu_16gb
python scripts/summarize_recovery.py --distance 3
```

**4. Hardware data.** Download Google Quantum AI's public datasets (both CC BY 4.0):

- *Quantum error correction below the surface code threshold* (Nature, 2025): [doi:10.5281/zenodo.13273331](https://doi.org/10.5281/zenodo.13273331); use the `google_72Q_surface_code_d3_d5_set1` folder.
- *Reinforcement learning control of quantum error correction* (2025): [doi:10.5281/zenodo.17566521](https://doi.org/10.5281/zenodo.17566521); use the `surface_code_distance_3_5_7` folder.

```bash
export GOOGLE_QEC_DATA=/path/to/google_72Q_surface_code_d3_d5_set1
python scripts/run_hardware_drift.py --patches d3_at_q5_5 d5_at_q5_5 --rounds 10 30 50 70 90 --out results/hardware/willow_set1_v2.csv
python scripts/run_hardware_recovery.py --patches d3_at_q5_5 d5_at_q5_5 --targets sample_17 sample_18 sample_19 --rounds 30 50 --out results/hardware/willow_recovery.csv
python scripts/run_hardware_finetune.py --patch d3_at_q5_5 --rounds 10 --noise fixed --recal --pre_epochs 60 --preds_dir results/hardware/preds --out results/hardware/willow_gnn_d3_at_q5_5_r10_fixed.csv
python scripts/paired_test_hardware.py --preds_dir results/hardware/preds --tag d3_at_q5_5_r10_fixed

RL=/path/to/surface_code_distance_3_5_7
python scripts/run_hardware_drift.py --root $RL --patches d5_0+0j d5_0+4j d5_4+0j d5_4+4j d7_0+0j --rounds 10 50 90 --ref traditional_calibration --out results/hardware/rl_control.csv
python scripts/dem_hyperedge_share.py --root $RL --patches d5_0+0j d5_0+4j d5_4+0j d5_4+4j d7_0+0j --rounds 10 50 90
```

**5. Numbers and figures**

```bash
python scripts/paper_numbers.py          # every reported number, with its source file, in one CSV
python scripts/plot_paper_figures.py     # all figures
```

## Citation

If you use this code, please cite it using the metadata in [`CITATION.cff`](CITATION.cff) or the Zenodo record, [doi:10.5281/zenodo.25617774](https://doi.org/10.5281/zenodo.25617774) (all versions; v1.0.0 is [doi:10.5281/zenodo.25617775](https://doi.org/10.5281/zenodo.25617775)).

## License

Apache License 2.0; see [`LICENSE`](LICENSE). The Google datasets are released by Google Quantum AI under CC BY 4.0.
