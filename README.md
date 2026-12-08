# Calibration drift in learned quantum error-correction decoders

Code for a benchmark of how surface-code decoders cope when a quantum processor's noise drifts away from the noise they were calibrated or trained on. It compares minimum-weight perfect matching (MWPM), at several levels of recalibration, with learned decoders (a graph neural network and a transformer). It does so in simulation, under seven controlled drift types, and on public Google surface-code hardware data.

> **Status:** work in progress. The results below are preliminary and will be updated when the study is complete.

## What the code does

- **Drift models.** Seven structured drift types on top of an SI1000-style circuit noise model, built with [Stim](https://github.com/quantumlib/Stim):
  - D0: global scaling;
  - D1: readout;
  - D2: one defective qubit;
  - D3: Z/X bias;
  - D4: spatial gradient;
  - D5: drift within a run;
  - D6: new correlated (crosstalk) errors.

  A weight-shift metric puts all seven types on one axis.
- **A calibration ladder for matching** ([PyMatching](https://github.com/oscarhiggott/PyMatching)):
  - frozen at the training noise;
  - recalibrated from detection events only (pairwise-correlation estimator with a prior);
  - rebuilt from the true noise (oracle);
  - correlated matching.
- **Learned decoders:**
  - a GATv2 graph neural network on the detector graph, trained at one noise level, over a range of noise levels, or conditioned on a per-shot noise estimate;
  - a transformer as an architecture check.
- **Recovery cost.** The number of calibration shots needed to recover 90% of the accuracy lost to drift.
- **Hardware.** Matching and a fine-tuned GNN on Google's public Willow surface-code data, with paired significance tests on identical shots.

## Repository layout

```
configs/        experiment configuration (base_config.yaml) and hardware profiles
src/circuits/   surface-code circuits, noise model and drift types
src/decoders/   MWPM (frozen, adaptive, oracle, correlated), GNN, transformer
src/training/   streamed training, noise conditioning, training protocol, resumable training
src/evaluation/ logical-error-rate estimation, drift sweeps, recovery curves
src/hardware/   loaders and decoders for public Google QEC data
scripts/        entry points for every experiment, summary, table and figure
tests/          unit and regression tests (pytest)
```

## Installation

Python 3.10 or later is recommended.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                        # optional: run the tests
```

Install PyTorch and PyTorch Geometric to match your CUDA version if you train on a GPU. Hardware settings, such as batch sizes and the number of workers, are chosen with `--profile`:

| Profile | Use it for |
| --- | --- |
| `local_4gb` | a small local GPU |
| `gpu_16gb` | a 16 GB GPU; the settings used for the reported results |
| `colab_pro` | a Colab Pro GPU |
| `cluster` | a large GPU node |

## Reproducing the study

All outputs go to `results/si1000/` by default (set in `configs/base_config.yaml`).

**1. Simulated test data under drift**

```bash
python scripts/generate_data.py --distance 3 --p_train 0.001
python scripts/generate_drift_data.py --distance 3 --drift all --profile gpu_16gb
```

**2. Train the learned decoders** (fresh Stim shots each epoch)

```bash
# single noise level, noise range x0.25-4, noise-conditioned
python scripts/train_all.py --distance 3 --decoders gnn --stream --noise fixed --tag fixed --profile gpu_16gb
python scripts/train_all.py --distance 3 --decoders gnn --stream --noise range --tag range --profile gpu_16gb
python scripts/train_all.py --distance 3 --conditioned --tag cond --profile gpu_16gb
```

Independent training runs use `--tag <name>_s1 --set experiment.seed=1 training.stream.seed=1`, and so on. At distance 5 the GNN was trained for 60 epochs of 4 × 10⁶ shots:

```bash
--set gnn.max_epochs=60 gnn.patience=15 training.stream.shots_per_epoch=4000000
```

**3. Drift sweeps, recovery cost and the calibration probe**

```bash
python scripts/run_structured_sweep.py --distance 3 --drift all --decoders gnn --tag range --profile gpu_16gb
python scripts/run_recovery_curve.py --distance 3 --drift all
python scripts/probe_gnn_calibration.py --distance 3 --tag cond
python scripts/summarize_seeds.py --distance 3 --profile gpu_16gb
python scripts/summarize_recovery.py --distance 3
```

**4. Hardware data.** The hardware experiments use Google Quantum AI's public surface-code data from *Quantum error correction below the surface code threshold* (Nature, 2025). Download the dataset from the paper's data-availability statement, then point the code at the `google_72Q_surface_code_d3_d5_set1` folder:

```bash
export GOOGLE_QEC_DATA=/path/to/google_72Q_surface_code_d3_d5_set1
python scripts/run_hardware_drift.py --patches d3_at_q5_5 d5_at_q5_5 --rounds 10 30 50 70 90 --out results/hardware/willow_set1.csv
python scripts/run_hardware_finetune.py --patch d3_at_q5_5 --rounds 10 --noise fixed --pre_epochs 60 --preds_dir results/hardware/preds
python scripts/paired_test_hardware.py --preds_dir results/hardware/preds --tag d3_at_q5_5_r10_fixed
```

**5. Numbers and figures**

```bash
python scripts/paper_numbers.py          # every reported number, with its source file, in one CSV
python scripts/plot_paper_figures.py     # all figures
```

Each number reported in the paper is generated by `scripts/paper_numbers.py` from the result files, together with the file and filter it came from.

## Preliminary results

These are distance-3 simulations at p = 0.001, with error rates given relative to matching rebuilt with the true noise (1 = perfectly calibrated matching; lower is better):

- **The type of drift matters more than its size.** Frozen matching reaches 2.02 under one defective qubit (×50), but stays at 0.99 when every error rate is scaled up to ×7.
- **Training diversity makes learned decoders robust.** A GNN trained over a range of noise levels beats frozen matching at all 42 drift points tested. The same network trained at one noise level ends at 1.23 under strong readout drift, worse than frozen matching's 1.15. A transformer shows the same pattern.
- **Recalibrating matching is cheap, except for new crosstalk.** About 4 × 10² to 3 × 10⁴ calibration shots recover 90% of the loss at distance 3, and 2 × 10⁴ to 6 × 10⁴ at distance 5. New correlated errors are not recovered even after 10⁶ shots.
- **Calibration data and the learned decoder.** A noise-conditioned GNN uses calibration data: under strong readout drift it goes from 1.10 to 1.02 with 1,000 calibration shots. Under one defective qubit it stays near 1.10 even with the true noise, where recalibrated matching reaches 0.99.
- **On Willow hardware** (distance 3, 10 rounds, 16 runs over about 15 hours), a GNN fine-tuned once has 0.96× the error of matching recalibrated on every run (95% interval 0.954–0.966). During a real drift event it loses 2.3%, against 4.2% for matching calibrated once. Correlated matching remains about 6% better than the GNN.

Distance-5 results for the learned decoders are in progress.

## Citation

If you use this code, please cite it using the metadata in [`CITATION.cff`](CITATION.cff). A reference to the accompanying paper will be added on publication.

## License

Apache License 2.0; see [`LICENSE`](LICENSE).

## Acknowledgements

This work uses Stim, PyMatching, PyTorch and PyTorch Geometric, and public data released by Google Quantum AI.
