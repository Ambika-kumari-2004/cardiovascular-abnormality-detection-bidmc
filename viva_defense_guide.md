# Viva & Mentor Defense Guide (Plain-English Cheat Sheet)

Use this quick guide when presenting the paper to **Prof. Arup Kumar Mohanty** or an external examiner. Every answer below maps directly to a verified table or figure in the paper.

---

## 1. What is the Core Story in 30 Seconds?
> "In our base paper (Singh & Dehalwar, *Smart Health* 2026), their SimCLR + CNN–BiLSTM–Attention deep model reported **96.66%** accuracy on random window splits—but when tested on **completely unseen patients**, accuracy dropped sharply to **68.03%** because the deep network memorized patient-specific waveform baselines.
>
> Instead of throwing a heavy neural network at a small 46-patient ICU dataset, we normalized each patient's ECG, PPG, and Respiration signals using **z-score normalization**, extracted **24 clinically meaningful biomarkers** (heart rate, HRV, pulse transit time, breathing frequency), and trained regularized **XGBoost / Random Forest** models under strict 5-fold patient-disjoint `GroupKFold`.
>
> Our XGBoost model improves unseen-patient accuracy to **82.49% (+14.46 percentage points over the base paper)** with **0.844 ROC-AUC** (Random Forest reaches **0.861 ROC-AUC**), runs in **7.95 ms on a normal CPU** (vs. ~25 ms on an RTX A5000 GPU), and uses only **162.2 KB** of memory."

---

## 2. Top Questions Your Mentor / Examiners Will Ask (and Exact Answers)

### Q1: "Why did you exclude 7 patients from BIDMC (46 instead of 53)?"
- **Answer:** "We ran an integrity audit on all 53 downloaded BIDMC files. Seven records (`bidmc_41`, `bidmc_44`–`49`) had empty 0-byte signal files locally, so we excluded them cleanly before feature extraction. That left **46 complete ICU patients = 690 windows** (48 s each, 30 s stride; 34.2% abnormal, 65.8% normal)."

### Q2: "How do you prove random splitting causes data leakage?"
- **Answer (Table V & Fig. 6a):** "We tested our *exact* 24-feature dataset under random 5-fold splitting (`StratifiedKFold`) vs. patient-disjoint `GroupKFold`. Under random splitting, XGBoost looked like **91.01% (AUC 0.961)**, and under honest `GroupKFold` it is **82.49% (AUC 0.844)**. That proves random splitting leaks patient identity across train and test folds."

### Q3: "How do you prove z-score normalization actually helped?"
- **Answer (Table V & Fig. 6b):** "Without per-subject z-score normalization, XGBoost drops to **80.27% accuracy and 0.785 ROC-AUC**. With z-score normalization, it rises to **82.49% accuracy and 0.844 ROC-AUC (+0.059 AUC)** because DC voltage offsets and sensor gain differences are stripped away."

### Q3b: "Did you run a statistical significance test or check decision thresholds?"
- **Answer (Section IV-B):** "Yes! Using McNemar's paired test across all 690 out-of-fold predictions, our multimodal XGBoost significantly beats unimodal ECG-only XGBoost ($\chi^2 = 35.62, p < 0.0001$). And if a hospital wants higher sensitivity so fewer abnormal events are missed, lowering the threshold from $\tau = 0.50$ to $\tau = 0.40$ raises sensitivity from **66.5% to 70.8%** (pooled F1 **0.739**, specificity **89.2%**)."

### Q4: "Why use all 3 signals (ECG + PPG + RESP) instead of just ECG?"
- **Answer (Table V & Fig. 6c):** "Under `GroupKFold`, ECG-only gets **0.706 AUC**, PPG-only gets **0.753 AUC**, and RESP-only gets **0.666 AUC**. Combining ECG+PPG+PTT gives **0.773 AUC**, and adding the 4 respiratory features jumps XGBoost to **0.844 AUC (+0.071 gain)**—because abnormal breathing rate (`RR > 20`) is one of the clinical alarm triggers."

### Q5: "Why did your Deep Learning DANN (1D-CNN + GRL) perform poorly (65.16%)?"
- **Answer (Section IV-D & Table VI):** "Three simple reasons: (1) only ~552 training windows per fold across 36–37 subjects is too small to train a 3-layer CNN plus a 54-class patient discriminator from scratch; (2) class imbalance (65.8% normal) caused full-batch training to swing wildly between folds; and (3) reversing gradients too early disrupted waveform filter learning. This proves **why** compact biomarkers + XGBoost win on modest ICU cohorts."

### Q6: "Why did your 68-feature Baseline-Delta and 22-feature Slope/PI stacking models perform slightly worse?"
- **Answer (Section IV-A):** "In 8-minute ICU snippets, a patient's very first window `f_0` may already be abnormal, so subtracting `f_0` adds noise across all later windows. And raw PPG AC/DC perfusion index still carries sensor-coupling differences across patients."

### Q7: "What are the honest limitations if an examiner pushes back?"
- **Answer (Section IV-F):** "Four honest points: (1) 46 BIDMC ICU subjects is a modest single-center cohort—next step is MIMIC-IV; (2) weak labels come from `[t, t+30 s]` vital-sign alarm thresholds rather than doctor-adjudicated long-term diagnoses; (3) recording-level z-score needs a short initial buffer, so real-time deployment would use rolling/causal normalization; (4) index-paired PTT is an approximation when beats are noisy."

---

## 3. Paper Structure Checklist (Matched to Prof. Arup Kumar Mohanty's Blueprint)
- **I. Introduction:** Background $\rightarrow$ Motivation $\rightarrow$ Problem Statement $\rightarrow$ 4 Enumerated Contributions $\rightarrow$ Paper Organization
- **II. Related Work:** (A) Prior Work on the Same Problem + (B) Prior Work on the Same Database (BIDMC) or Similar Approaches + **Table I** (11-row Comparative Taxonomy)
- **III. Proposed Methodology:** Cohort Audit (Table II) $\rightarrow$ Normalization & Labeling (Eqs. 1–2, Figs. 1–2) $\rightarrow$ 24 Biomarkers (Eq. 3, Table III) $\rightarrow$ Tree Ensembles & DANN (Eq. 4) $\rightarrow$ `GroupKFold` Protocol
- **IV. Experimental Results and Discussion:** Main Benchmark (Table IV, Figs. 3–4) $\rightarrow$ Controlled Ablations (Table V, Fig. 6) $\rightarrow$ Interpretability (Fig. 5) $\rightarrow$ Fold Variance & DANN Failure (Table VI) $\rightarrow$ CPU Footprint (Table VII) $\rightarrow$ Limitations
- **V. Conclusion and Future Work** + **25 Verified IEEE References**
