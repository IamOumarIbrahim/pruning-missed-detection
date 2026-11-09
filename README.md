<div align="center">

# Model Compression and Input Optimization Co-Design for Edge Driver Monitoring Systems

**Oumar Mamoun Ibrahim**, **Mohamad Khairi bin Ishak**, **Ahmed Atef Abouelhamd** — University of Sharjah

![Status](https://img.shields.io/badge/Status-Research-black)
![Python](https://img.shields.io/badge/Python-3.10%2B-black)
![License](https://img.shields.io/badge/License-MIT-black)

<img src="results/figures/tradeoff.png" alt="Test macro-recall against compute for INT8 models" width="800">

*Figure 1: Test macro-recall of INT8 configurations across compute budgets, where the ring marks the cheapest safe model above the 81.4% safety floor.*

</div>

## Summary

Edge driver monitoring systems (DMS) must detect driver distraction and drowsiness in real time under strict compute and memory limits. This work evaluates structured channel pruning, 8-bit integer (INT8) quantization, and input transformations on YOLO11n using a subject-disjoint split on the Driver Monitoring Dataset (DMD). The co-designed 160 px overlapping collage with 30% channel pruning and post-training quantization (PTQ) achieves 81.5% test macro-recall at 0.27 GFLOPs and 2.1 MB storage. This configuration delivers a 24.5x compute reduction and a 4.8x storage reduction relative to the full-precision baseline while preserving safety compliance.

## Key results

The overlapping collage at 320 px achieves the highest recall, while the 160 px pruned collage provides the most compact safe model.

| Configuration | Resolution / px | Sparsity / % | Precision / format | Macro-Recall / % | Compute / GFLOPs | Storage / MB | Safety Floor Pass |
|---|---:|---:|---|---:|---:|---:|:---:|
| Baseline (FP32) | 640 | 0 | FP32 | 86.4 | 6.50 | 10.1 | ✔ |
| Full Resolution QAT | 640 | 70 | INT8 QAT | 84.8 | 2.16 | 1.3 | ✔ |
| Highest Recall Collage | 320 | 0 | INT8 PTQ | **92.9** | 1.61 | 3.0 | ✔ |
| Cheapest Safe Co-Design | 160 | 30 | INT8 PTQ | 81.5 | **0.27** | **2.1** | ✔ |
| Over-Pruned Collage (Fails) | 160 | 50 | INT8 PTQ | 73.8 | 0.21 | 1.7 | ✘ |

## Figures

<p align="center">
  <img src="results/figures/calibration.png" alt="PTQ recall across seeds before and after calibration fix" width="750"><br>
  <em>Figure 2: Moving-average calibration fixes seed instability in post-training quantization recall without degrading mean average precision.</em>
</p>

<p align="center">
  <img src="paper/figures/input_methods.png" alt="Comparison of input methods" width="750"><br>
  <em>Figure 3: Input processing comparison showing full frame resize, static crop, and overlapping collage layouts on driver frames.</em>
</p>

## Reproduce

Ensure Python 3.10+ is installed along with dataset annotations and frame sequences following `data/README.md`.

```bash
git clone https://github.com/IamOumarIbrahim/pruning-missed-detection.git
cd pruning-missed-detection
pip install -r requirements.txt

# Build input partitions (crop, collage, and resized inputs)
python scripts/build_partitions.py

# Train baseline and compressed variants
python scripts/train.py baseline

# Run evaluation, scoring, and profiling
python scripts/evaluate.py
python scripts/score.py
python scripts/profile_models.py
python scripts/report.py

# Generate manuscript assets and build paper
python scripts/paper_assets.py
python scripts/build_paper.py
pytest tests
```

<details>
<summary>Repository layout</summary>

```text
├── configs/     # Experiment configurations and geometry definitions
├── data/        # Annotations, splits, and dataset documentation
├── dms/         # Compression library (pruning, quantization, metrics)
├── docs/        # Audit trails, legacy notes, and experimental protocols
├── paper/       # LaTeX source, IEEE template, figures, and compiled PDFs
├── results/     # Metric tables, uncertainty estimates, and trade-off figures
├── scripts/     # Training, evaluation, profiling, and reporting pipelines
└── tests/       # Unit tests for transforms, metrics, and pruning logic
```

</details>

## Citation

```bibtex
@inproceedings{ibrahim2027codesign,
  title     = {Model Compression and Input Optimization Co-Design for Edge Driver Monitoring Systems},
  author    = {Ibrahim, Oumar Mamoun and bin Ishak, Mohamad Khairi and Abouelhamd, Ahmed Atef},
  booktitle = {Proc. ICAUC 2027},
  year      = {2027}
}
```

## Affiliation & License

Oumar Ibrahim, Mohamad Khairi bin Ishak, and Ahmed Atef Abouelhamd, University of Sharjah. Released under the [MIT License](LICENSE).
