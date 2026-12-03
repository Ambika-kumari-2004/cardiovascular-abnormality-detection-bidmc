# Subject-Independent Cardiovascular Abnormality Detection Using Invariant Multimodal Biomarkers and Gradient-Boosted Ensembles

Code, experimental ablation scripts, figures, and IEEE conference manuscript for subject-independent cardiovascular abnormality detection on the PhysioNet BIDMC PPG and Respiration dataset.

## Key Results (5-Fold Patient-Disjoint `GroupKFold`, 46 Subjects / 690 Windows)

| Model | Features | Accuracy (%) | ROC-AUC | F1-Score | Hardware / Latency |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Singh & Dehalwar (2026) [Baseline] | Raw (SimCLR) | 68.03 | 0.774 | 0.654 | RTX A5000 GPU (~25 ms) |
| DANN (1D-CNN + GRL) | Raw + 4 | 65.16 ± 10.48 | 0.609 ± 0.198 | 0.381 ± 0.315 | GPU / CPU |
| Gradient Boosting | 24 | 79.39 ± 8.20 | 0.828 ± 0.048 | 0.642 ± 0.153 | Standard CPU |
| Random Forest | 24 | 81.73 ± 6.13 | **0.861** ± 0.085 | 0.601 ± 0.210 | Standard CPU (653.7 KB) |
| **XGBoost (Proposed)** | **24** | **82.49** ± 6.07 | 0.844 ± 0.077 | **0.642** ± 0.177 | **Standard CPU (7.95 ms, 162.2 KB)** |

## Reproduction Steps

1. **Download PhysioNet BIDMC CSVs:**
   ```bash
   python download_bidmc.py
   ```
   *(Note: Seven zero-byte recordings `bidmc_41`, `bidmc_44`–`bidmc_49` are automatically excluded during preprocessing, retaining 46 verified ICU subjects / 690 48-s windows.)*

2. **Run Core 5-Fold `GroupKFold` Benchmark:**
   ```bash
   python benchmark_models.py
   ```

3. **Run Controlled Ablations (Leakage, Z-Score Normalization, Modalities, CPU Latency):**
   ```bash
   python run_ablations.py
   python plot_ablations.py
   ```

4. **Compile IEEE Paper:**
   Upload `ieee_paper_overleaf.zip` directly to Overleaf (`main.tex` + `fig1`–`fig6`).

## Authors
- Amisha Gupta, Ambika Kumari, Prabhudatta Pradhan, Lanka Sai Sidharth, and Dr. Arup Kumar Mohanty  
  *Department of CSE-AI, GITA Autonomous College, Bhubaneswar, India*
