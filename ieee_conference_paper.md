# Subject-Independent Cardiovascular Abnormality Detection Using Invariant Multimodal Biomarkers and Gradient-Boosted Ensembles

**1st Amisha Gupta** — *Department of CSE-AI, GITA Autonomous College, Bhubaneswar, India* (`amigupra122002@gmail.com`)  
**2nd Ambika Kumari** — *Department of CSE-AI, GITA Autonomous College, Bhubaneswar, India* (`singhambika040@gmail.com`)  
**3rd Prabhudatta Pradhan** — *Department of CSE-AI, GITA Autonomous College, Bhubaneswar, India* (`pprabhudatta2006@gmail.com`)  
**4th Lanka Sai Sidharth** — *Department of CSE-AI, GITA Autonomous College, Bhubaneswar, India* (`lsaisidharth143@gmail.com`)  
**5th Dr. Arup Kumar Mohanty** — *Department of CSE-AI, GITA Autonomous College, Bhubaneswar, India* (`arup_cseaiml@gita.edu.in`)

---

***Abstract***—Continuous bedside cardiovascular monitors often report high diagnostic accuracy under random signal-segment splitting, yet degrade substantially when evaluated on previously unseen patients because of inter-subject differences in baseline heart rate, waveform morphology, tissue perfusion, and sensor gain. In recent multimodal intensive care unit (ICU) waveform research on the PhysioNet Beth Israel Deaconess Medical Center (BIDMC) dataset, classification accuracy fell by 28.63 percentage points—from 96.66% under window-level splitting to 68.03% under subject-independent evaluation. In this study, we investigate whether compact, physiologically invariant biomarkers extracted from synchronized electrocardiogram (ECG), photoplethysmogram (PPG), and thoracic impedance respiration waveforms generalize more reliably to unseen patients than end-to-end adversarial deep learning on modest clinical cohorts. Following an integrity audit of BIDMC that removes seven zero-byte recordings, we evaluate 46 complete patient records (690 48-s windows) under strict five-fold patient-disjoint `GroupKFold` cross-validation. We benchmark three regularized tree ensembles built on 24 per-subject $z$-scored physiological biomarkers against two calibrated stacking variants (68 baseline-delta features and 22 hemodynamic trajectory features) and a dual-stream one-dimensional convolutional domain-adversarial neural network (DANN) with a gradient reversal layer. Extreme Gradient Boosting (XGBoost) achieves 82.49% mean unseen-subject accuracy (+14.46 percentage points over the 68.03% baseline), 0.844 mean ROC-AUC (0.856 pooled), 0.642 F1-score, and 90.7% pooled specificity, while Random Forest attains 0.861 mean ROC-AUC (0.872 pooled). Conversely, training the convolutional DANN from scratch on 552 training windows per fold yields 65.16% accuracy and 0.609 ROC-AUC due to small-sample optimization instability. Controlled ablations confirm the role of per-subject normalization, multimodal fusion, and patient-disjoint splitting, while end-to-end CPU execution takes 7.95 ms per 48-s window with a 162.2 KB model footprint.

***Index Terms***—cardiovascular monitoring, electrocardiogram, photoplethysmogram, subject-independent validation, gradient boosting, domain adaptation, BIDMC dataset

---

## I. INTRODUCTION

### A. Background
Cardiovascular diseases (CVDs) remain the leading cause of global mortality, accounting for roughly 17.9 million deaths annually [1]. Standard clinical diagnostic modalities—such as 12-lead electrocardiography (ECG), Holter monitoring, echocardiography, and stress testing—provide high diagnostic fidelity, but remain episodic, resource-intensive, and confined to hospital settings [2]. Consequently, transient arrhythmias, intermittent hypoxemic episodes, and acute hemodynamic instability frequently go undetected between clinical visits. Continuous physiological surveillance via bedside intensive care unit (ICU) monitors and wearable sensor patches addresses this gap by capturing synchronized multimodal waveforms, primarily Lead II ECG, fingertip photoplethysmogram (PPG), and thoracic impedance respiration (RESP) [3], [4].

### B. Motivation
Over the past decade, deep learning and hybrid machine learning models have reported accuracies exceeding 90%–99% on continuous cardiac and respiratory waveform segments [2], [5], [6]. However, a persistent methodological pitfall undermines clinical translation: many published evaluations partition overlapping windows randomly across the pooled dataset rather than strictly by patient identifier [7], [8]. When segments from the same patient appear in both training and test partitions, high-capacity models exploit individual biometric signatures—such as resting heart rate, QRS polarity, peripheral pulse morphology, and sensor DC voltage offsets—to memorize patient identity and copy dominant recording labels. In real hospital deployment, where an early-warning monitor must evaluate newly admitted patients with zero prior calibration history, such patient-memorization shortcuts fail catastrophically.

### C. Problem Statement
The severity of this cross-subject generalization gap was recently demonstrated by Singh and Dehalwar [1] on the PhysioNet Beth Israel Deaconess Medical Center (BIDMC) PPG and Respiration dataset [3]. Although their SimCLR-pretrained CNN–BiLSTM–Attention architecture achieved 96.66% accuracy (0.963 ROC-AUC) under an 80:20 window-level split, accuracy collapsed by 28.63 percentage points to 68.03% (0.7744 ROC-AUC, 0.6541 F1-score) once evaluated under subject-independent grouped cross-validation, while requiring 370,867–1.11M parameters and GPU acceleration.

This study addresses a fundamental question for clinical machine learning on modest-sized bedside cohorts ($N < 1{,}000$ windows): *Can compact, physiologically invariant multimodal biomarkers combined with regularized gradient-boosted tree ensembles close the cross-subject generalization gap more reliably and with far lower computational overhead than end-to-end domain-adversarial deep neural networks?*

### D. Contributions
The main contributions of this work are summarized as follows:
1. **Leak-Free Patient-Disjoint Benchmark:** After auditing all 53 BIDMC records and excluding seven corrupted zero-byte signal files, we establish a reproducible five-fold `GroupKFold` benchmark over 46 complete ICU patients (690 48-s windows) and explicitly quantify accuracy inflation between random window splitting and unseen-subject evaluation.
2. **Subject-Invariant Multimodal Feature Set:** We formulate a compact 24-descriptor physiological representation spanning per-recording $z$-scored ECG rhythm and heart rate variability (HRV), PPG hemodynamics, pulse transit time (PTT) coupling, and Fourier respiratory dynamics, eliminating DC offset and amplitude-gain biases.
3. **Systematic Paradigm Comparison:** Under identical patient-disjoint splits, we compare three regularized tree ensembles (Random Forest, Gradient Boosting, and XGBoost) and two domain-calibration stacking ablations (68 baseline-delta and 22 trajectory/perfusion features) against a dual-stream 1D-CNN domain-adversarial neural network (DANN) with gradient reversal, diagnosing why small-cohort adversarial training collapses.
4. **Controlled Ablations and Edge-Ready Footprint:** We empirically isolate the gains from per-subject normalization and multimodal fusion (ECG + PPG + RESP) over unimodal baselines, verify physiological alignment via fold-averaged feature gain importance, and profile pure-CPU latency (7.95 ms/window) and memory footprint (162.2 KB).

### E. Organization of the Paper
The remainder of this paper is organized as follows. Section II reviews related literature organized by problem domain, shared datasets, and modeling approaches. Section III details the BIDMC cohort audit, signal normalization, biomarker extraction, tree ensembles, and DANN baseline. Section IV presents experimental results, ablation studies, interpretability analysis, failure diagnostics, and limitations. Section V concludes the paper with future research directions.

---

## II. RELATED WORK

### A. Prior Work on the Same Problem: Multimodal Cardiovascular Monitoring and Cross-Subject Generalization
Early automated cardiovascular screening focused primarily on unimodal ECG classification. Ganeshkumar *et al.* [9] trained an explainable multilabel CNN with Gradient-weighted Class Activation Mapping (Grad-CAM) on 12-lead ECG records from the China Physiological Signal Challenge 2018, achieving 96.2% subset accuracy and a 0.967 F1-score, though without multimodal context or wearable deployment. Narotamo *et al.* [10] compared 1D temporal models against 2D image-transformed ECG classifiers on PTB-XL and observed that 1D recurrent networks outperformed 2D CNNs (79.67% sensitivity and 81.04% specificity via a 1D GRU), noting that multimodal fusion added complexity without consistent gains on single-modality benchmarks. Ayano *et al.* [11] reported 89.84% test accuracy on PTB-XL and 97.82% on CODE-15% using an interpretable multichannel deep architecture, while Mondal *et al.* [12] focused on CNN-based ECG signal quality screening for noisy wearable recordings.

To capture richer hemodynamic and respiratory context, several studies fused multiple physiological waveforms. Pal and Mahadevappa [13] developed an adaptive multidimensional dual-attentive deep CNN (AMDA-DCNN) fusing ECG and PPG signals across 300 subjects, obtaining 80.0% accuracy, 0.79 AUC, and 0.78 F1-score, but noted limited external generalizability. Yu *et al.* [2] combined ECG and PPG via a CNN–LSTM ensemble for real-time stroke prediction in walking elderly participants (99.15% accuracy). Lu *et al.* [14] integrated wearable ECG and respiratory features with a CNN for early cardiorespiratory complication detection (95% sensitivity, 92% specificity), and Zhu *et al.* [5] fused ECG and phonocardiogram (PCG) signals via a multi-branch residual network on PhysioNet/CinC 2016 data (93.1% accuracy, 0.967 AUC).

Crucially, landmark ECG methodology studies have long cautioned that random segment-level evaluation masks severe cross-patient failure. De Chazal *et al.* [7] established the strict DS1/DS2 inter-patient benchmark on the MIT-BIH Arrhythmia Database, and Luz *et al.* [8] systematically documented how intra-patient heartbeat mixing inflates accuracy above 98% while inter-patient generalization drops steeply on unseen individuals. Despite these warnings, most recent multimodal wearable frameworks continue to report held-out segment splits without isolating subject-disjoint performance.

**TABLE I — COMPARATIVE SUMMARY OF REPRESENTATIVE RELATED WORKS**

| Study (Year) | Relation | Dataset & Modalities | Method / Features | Validation Split | Reported Metrics | Key Limitation / Gap |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| de Chazal *et al.* (2004) [7] | Same Problem (Inter-patient) | MIT-BIH (44 rec.), 2-lead ECG | Morphology + RR intervals, LDA | Strict inter-patient (DS1/DS2) | Benchmark inter-patient baseline | Unimodal ECG; heartbeat-level arrhythmia only |
| Pimentel *et al.* (2017) [3] | Same Database (BIDMC) | BIDMC (53 ICU subj.), PPG + RESP | AR models + SQI fusion | Recording-wise evaluation | RR MAE < 2 bpm | Respiratory rate estimation only; no risk classification |
| Yu *et al.* (2022) [2] | Same Problem | Elderly walking cohort, ECG + PPG | CNN–LSTM ensemble | Held-out segment split | Acc: 99.15%, F1: 99.11% | Task-specific walking protocol; lacks ICU generalization |
| Pal & Mahadevappa (2023) [13] | Same Problem | Private (300 subj.), ECG + PPG | Dual-attentive DCNN | Held-out clinical split | Acc: 80.0%, AUC: 0.79, F1: 0.78 | Private cohort; no respiration or subject-disjoint CV |
| Ganeshkumar *et al.* (2023) [9] | Same Problem | CPSC 2018 (6,591 rec.), 12-lead ECG | CNN + Grad-CAM (XAI) | Train/test split (280 test) | Acc: 96.2%, F1: 0.967 | 12-lead clinic ECG; not multimodal or wearable |
| Narotamo *et al.* (2024) [10] | Same Problem | PTB-XL, 1D/2D ECG | 1D GRU, CNN, fusion | Stratified fold split | Sens: 79.67%, Spec: 81.04% | Unimodal ECG; fusion added overhead without gain |
| Lu *et al.* (2024) [14] | Same Problem | Wearable cohort, ECG + RESP | CNN on HRV & RR features | Subject/scenario splits | Sens: 95%, Spec: 92% | Requires wireless cloud pipeline; lacks PPG coupling |
| Botros *et al.* (2025) [18] | Similar Approach | ECG + tabular clinical records | CNN + XGBoost late fusion | Cross-validated clinical split | Explainable HF detection | Combines lab records; not pure continuous waveform |
| John *et al.* (2025) [4] | Same Database | BIDMC + CapnoBase, ECG + PPG | Multimodal RR fusion | Cross-dataset / recording | Robust RR estimation | Focuses on RR regression rather than distress triage |
| Singh & Dehalwar (2026) [1] | Base Paper (Same Problem & DB) | BIDMC (53 subj., 795 win.), ECG+PPG+RESP | SimCLR + CNN–BiLSTM–Attention + Focal Loss | 80:20 window split vs. grouped CV | Window: 96.66% (AUC 0.963); **Subject: 68.03% (AUC 0.774)** | **28.63% drop** on unseen subjects; 370k–1.11M params, GPU runtime |
| **Proposed Framework** | **Same Problem & DB** | **BIDMC (46 valid subj., 690 win.), ECG+PPG+RESP** | **Per-subject z-score + 24 invariant biomarkers + XGBoost / RF** | **Strict 5-fold patient-disjoint GroupKFold** | **XGB: 82.49% (AUC 0.844); RF: 81.73% (AUC 0.861)** | **+14.46 pp over [1]; 7.95 ms CPU; 162.2 KB model** |

### B. Prior Work Using the Same Database or Similar Approaches

#### 1) Same Database (BIDMC / MIMIC-II)
Pimentel *et al.* [3] curated the PhysioNet BIDMC PPG and Respiration dataset from MIMIC-II (53 adult ICU recordings, 125 Hz waveforms, 1 Hz numerics) to benchmark pulse-oximetry respiratory rate estimation. John *et al.* [4] recently leveraged BIDMC to validate multimodal respiratory fusion across varying sensing conditions. Extending BIDMC from respiratory regression to acute abnormality detection, Singh and Dehalwar [1] introduced weak supervision derived from 1 Hz vital-sign alarm thresholds ($\text{HR} > 100$ or $< 50$ bpm, $\text{SpO}_2 < 90\%$, $\text{RR} > 20$ breaths/min) and trained a SimCLR-pretrained CNN–BiLSTM–Attention network. While achieving 96.66% accuracy under window-level partitioning, their grouped subject-independent evaluation dropped to 68.03% accuracy (95% CI: 0.4446–0.8102, ROC-AUC 0.7744, F1 0.6541), exposing substantial cross-patient fragility.

#### 2) Similar Approaches (Physiological Biomarkers, Tree Boosting, and Adversarial Adaptation)
Gradient-boosted decision trees and random forests [15], [16], [17] remain highly competitive on structured physiological descriptors because axis-aligned splits accommodate heterogeneous physical scales without requiring massive sample counts. On clinical tabular data, Islam *et al.* [19] used stacking ensembles for cardiovascular risk stratification (91% binary F1), Nissa *et al.* [20] benchmarked AdaBoost, CatBoost, LightGBM, and Gradient Boosting, and Chakraborty *et al.* [21] reported 99.56% accuracy with post-processing SVM–RF–GB ensembles. Bridging waveforms and tree ensembles, Anbazhagan *et al.* [22] integrated CardioXGBoost with LSTM networks, Jain *et al.* [23] paired wearable ECG and bioimpedance features with LightGBM, and Botros *et al.* [18] combined CNN waveform embeddings with XGBoost for explainable heart failure detection. In parallel, Ganin *et al.* [24] proposed Domain-Adversarial Neural Networks (DANN) with a Gradient Reversal Layer (GRL) to suppress domain-specific latent features—an approach conceptually suited to removing patient identity, yet largely untested against compact invariant biomarkers on small ICU cohorts. Table I synthesizes these studies and highlights the validation gap addressed in this paper.

---

## III. PROPOSED METHODOLOGY

Fig. 1 illustrates the dual-branch experimental architecture comparing Branch A (24 subject-invariant physiological biomarkers paired with regularized tree ensembles) against Branch B (an end-to-end 1D-CNN DANN baseline) under identical five-fold patient-disjoint `GroupKFold` splits.

### A. Study Cohort and Integrity Audit
Experiments are conducted on the public PhysioNet BIDMC PPG and Respiration dataset [3], comprising critically ill adult ICU recordings sampled at $f_s = 125\text{ Hz}$ for waveforms and $1\text{ Hz}$ for bedside numeric vitals over approximately 8 min per patient. Although the repository indexes 53 subjects (`bidmc_01` through `bidmc_53`), a file-level integrity audit revealed that seven local recordings (`bidmc_41` and `bidmc_44` through `bidmc_49`) contained empty zero-byte signal files. Excluding these corrupted files yields a verified cohort of 46 complete patient records, summarized in Table II. Admissions span the medical ICU (40 patients), coronary care unit (5 patients), and surgical ICU (1 patient). Across the 43 subjects with numeric age entries, mean age is $63.91 \pm 17.21$ years (range 19–88 years, plus two patients recorded as 90+ years and one missing entry); gender comprises 29 female, 16 male, and 1 unspecified patient.

**TABLE II — BIDMC STUDY COHORT CHARACTERISTICS AFTER INTEGRITY AUDIT**

| Attribute | Verified Cohort Value |
| :--- | :--- |
| Valid / Indexed Recordings | 46 / 53 (7 zero-byte files excluded) |
| Waveform Sampling Rate ($f_s$) | 125 Hz (Lead II ECG, PPG, RESP) |
| Bedside Numerics Rate | 1 Hz (HR, $\text{SpO}_2$, Respiratory Rate) |
| ICU Care Units | MICU: 40, CCU: 5, SICU: 1 |
| Age (43 numeric entries) | $63.91 \pm 17.21$ years (19–88; 2 aged 90+) |
| Gender Distribution | Female: 29, Male: 16, Unspecified: 1 |
| Segmented Windows ($N$) | 690 (48 s window, 30 s stride) |
| Class Distribution | 236 Abnormal (34.2\%) / 454 Normal (65.8\%) |

![Pipeline Architecture](fig1_pipeline_architecture.png)  
*Fig. 1. Proposed experimental pipeline comparing Branch A (per-subject z-score normalization, 24 invariant physiological biomarkers, and regularized tree ensembles) against Branch B (dual-stream 1D-CNN and biomarker domain-adversarial network with gradient reversal) under strict five-fold patient-disjoint `GroupKFold` validation.*

![Signal Window](fig2_signal_window.png)  
*Fig. 2. Representative standardized multimodal window from subject `bidmc_01`: the first 12 s of normalized Lead II ECG with R-peaks, fingertip PPG with pulse peaks, impedance respiration, and the full 48 s numeric timeline exceeding the tachypnea threshold ($\text{RR} > 20$ breaths/min).*

### B. Per-Subject Normalization and Weak Clinical Labeling
From each valid recording, we extract Lead II ECG ($x_{\text{ecg}}$), fingertip PPG ($x_{\text{ppg}}$), and thoracic impedance respiration ($x_{\text{resp}}$), replacing any nonfinite values with zeros. To remove patient-specific sensor gain and baseline DC voltage offsets while preserving temporal morphology, each modality $c \in \{\text{ecg}, \text{ppg}, \text{resp}\}$ is independently standardized per recording via $z$-score normalization:

$$\tilde{x}_c = \frac{x_c - \mu_c}{\sigma_c + \epsilon} \qquad (1)$$

where $\mu_c$ and $\sigma_c$ are the recording-level mean and standard deviation of channel $c$, and $\epsilon = 10^{-8}$ prevents division by zero.

Each standardized trace is segmented into 48-s windows ($W = 6000$ samples at $125\text{ Hz}$) with a 30-s stride ($S = 3750$ samples), producing $N = 690$ multimodal segments (Fig. 2). Following the ICU triage thresholds used in [1], binary ground-truth labels $y \in \{0, 1\}$ are derived from the 1 Hz bedside numerics over the 30-s interval $[t, t + 30\text{ s}]$ anchored at window start time $t$:

$$y = \mathbb{I}\left(\text{HR}_{\max} > 100 \lor \text{HR}_{\min} < 50 \lor \text{SpO}_{2,\min} < 90 \lor \text{RR}_{\max} > 20\right) \qquad (2)$$

where $\mathbb{I}(\cdot)$ is the indicator function, $\text{HR}$ is in bpm, $\text{SpO}_2$ in percent, and $\text{RR}$ in breaths/min. This produces 236 abnormal windows (34.2\%) and 454 normal baseline windows (65.8\%). Because $[t, t + 30\text{ s}]$ overlaps the observation window $[t, t + 48\text{ s}]$, this formulation explicitly evaluates concurrent physiological abnormality detection.

### C. Invariant Multimodal Biomarker Extraction
To capture clinically interpretable cardiopulmonary state without memorizing subject identity, we extract 24 descriptors (Table III) per 48-s window across four physiological groups:

1. *ECG Rhythm and HRV (11 features):* R-peaks are localized using refractory-constrained peak finding (minimum spacing $0.35 f_s$ samples, prominence $0.4$). From successive beat intervals $RR_i$ (in seconds), instantaneous heart rate $HR_i = 60 / RR_i$ provides mean, standard deviation, minimum, and maximum HR, alongside standard time-domain HRV indices [25]: SDNN, RMSSD, and pNN50 (proportion of successive interval differences $> 50$ ms). Four waveform moments—standard deviation, skewness, kurtosis, and mean absolute first difference (line length)—summarize QRS dispersion and signal energy.
2. *PPG Hemodynamics and Morphology (7 features):* Arterial systolic peaks on normalized PPG (minimum spacing $0.35 f_s$, prominence $0.3$) yield pulse-rate mean, pulse-rate standard deviation, and pulse-interval standard deviation, complemented by PPG standard deviation, skewness, kurtosis, and mean squared energy.
3. *Cardiorespiratory Coupling via PTT (2 features):* Approximate beat-to-beat arterial pulse transit time is computed from matched ECG R-peaks and PPG systolic peaks as:

$$\text{PTT}_k = \frac{\left| t_{\text{ppg}, k} - t_{\text{ecg}, k} \right|}{f_s} \qquad (3)$$

summarized by window mean and standard deviation across paired beats.
4. *Respiration Dynamics (4 features):* Breath peaks spaced by at least $1.5 f_s$ samples estimate respiratory rate, while the real fast Fourier transform (FFT) spectrum provides the dominant respiratory frequency. Respiration standard deviation and skewness complete the 24-feature vector.

When noisy segments yield fewer than the minimum required peaks, physiologically neutral fallback defaults are substituted so feature vectors remain dense and finite.

**TABLE III — TAXONOMY OF THE 24 SUBJECT-INVARIANT PHYSIOLOGICAL BIOMARKERS**

| Modality / Group | Extracted Descriptors | Count |
| :--- | :--- | :---: |
| ECG Rate & HRV | HR (mean, std, min, max), SDNN, RMSSD, pNN50 | 7 |
| ECG Morphology | Signal std, skewness, kurtosis, mean line length | 4 |
| PPG Hemodynamics | Pulse HR (mean, std), pulse interval std | 3 |
| PPG Morphology | Signal std, skewness, kurtosis, mean squared energy | 4 |
| Cardiorespiratory | Pulse transit time ($\text{PTT}$) mean and std | 2 |
| Respiration | Peak breath rate, FFT dominant freq., std, skewness | 4 |
| **Total** | **Compact Invariant Feature Vector** | **24** |

### D. Regularized Tree Ensembles and Calibration Ablations
On the 24-descriptor tabular representation, we evaluate three regularized tree-ensemble classifiers:
- **Random Forest (RF) [15]:** 150 trees, maximum depth 6;
- **Gradient Boosting (GB) [16]:** 100 trees, maximum depth 4, learning rate 0.08;
- **XGBoost [17]:** 120 trees, maximum depth 4, learning rate 0.08, logistic loss objective.

To evaluate whether patient-relative calibration or hemodynamic trend features yield further gains, we also test two stacking ensembles (XGBoost, RF, and GB base learners combined via a logistic regression meta-classifier with 3-fold internal cross-validation and training-fold F1 threshold optimization):
- **Stacking with Baseline-Delta Calibration (68 features):** Expands the descriptor set to 34 features—adding median HR, 10th–90th percentile HR spread, pNN20, and Welch power spectral bands (VLF, LF, HF, LF/HF)—concatenated with 34 patient-relative delta features $\Delta \mathbf{f}_j = \mathbf{f}_j - \mathbf{f}_0$ referenced to the patient's initial window $\mathbf{f}_0$.
- **Stacking with Trajectory and Perfusion Index (22 features):** Incorporates linear within-window HR slope, alarm-proximity margins ($\text{HR}_{\max} - 100$ and $50 - \text{HR}_{\min}$), and raw-PPG AC/DC perfusion index (PI) as a surrogate for $\text{SpO}_2$.

### E. Domain-Adversarial Waveform Baseline (DANN)
To directly contrast hand-engineered invariant biomarkers against end-to-end adversarial representation learning, we evaluate *SubjectInvariantCardioNet*, a dual-stream PyTorch architecture combining a 1D-CNN waveform encoder and a compact biomarker stream. Three strided Conv1D–BatchNorm–ReLU blocks (channel widths $3 \rightarrow 32 \rightarrow 64 \rightarrow 128$, kernel sizes 7, 5, and 3, max-pooling, and global adaptive average pooling) encode $(3, 6000)$ waveforms into a 128-dimensional latent embedding $\mathbf{z}_{\text{raw}}$. Simultaneously, a linear–BatchNorm–ReLU branch maps four standardized biomarkers (SDNN, RMSSD, PTT, and dominant respiratory frequency) to a 16-dimensional vector $\mathbf{z}_{\text{bio}}$.

Concatenated embeddings $[\mathbf{z}_{\text{raw}}, \mathbf{z}_{\text{bio}}]$ pass to a two-layer task classifier predicting $y$, while $\mathbf{z}_{\text{raw}}$ passes through a GRL [24] into a 54-way patient identity discriminator. During backpropagation, the GRL reverses gradients scaled by $\alpha_p = \frac{2}{1 + \exp(-10p)} - 1$ over training progress $p \in [0, 1]$, minimizing:

$$\mathcal{L} = \mathcal{L}_{\text{BCE}}(\hat{y}, y) + \lambda \, \mathcal{L}_{\text{CE}}(\hat{s}, s) \qquad (4)$$

where $\mathcal{L}_{\text{BCE}}$ is binary cross-entropy with logits for clinical distress, $\mathcal{L}_{\text{CE}}$ is cross-entropy across patient IDs $s$, and $\lambda = 0.3$. Models are trained for 40 epochs per fold using Adam (learning rate $10^{-3}$, weight decay $10^{-4}$).

### F. Subject-Independent Validation Protocol
All models are evaluated using identical five-fold `GroupKFold` splits grouped strictly by patient identifier, placing 36–37 subjects in training and 9–10 completely unseen subjects in testing per fold with zero subject overlap. We report mean and standard deviation across folds for accuracy, ROC-AUC, F1-score, precision, and recall, alongside pooled out-of-fold ROC curves and confusion matrices over all 690 windows.

---

## IV. EXPERIMENTAL RESULTS AND DISCUSSION

### A. Subject-Independent Benchmark Performance
Table IV, Fig. 3, and Fig. 4 summarize five-fold patient-disjoint performance across all evaluated approaches relative to the unseen-subject benchmark reported by Singh and Dehalwar [1].

**TABLE IV — FIVE-FOLD SUBJECT-INDEPENDENT PERFORMANCE ON THE BIDMC COHORT (MEAN ± STD)**

| Model / Configuration | Features | Accuracy (%) | ROC-AUC | F1-Score | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Singh & Dehalwar [1]ᵃ | Raw (SimCLR) | 68.03 | 0.774 | 0.654 | 0.739 | 0.678 |
| DANN (1D-CNN + GRL) | Raw + 4 | 65.16 ± 10.48 | 0.609 ± 0.198 | 0.381 ± 0.315 | 0.383 ± 0.340 | 0.461 ± 0.371 |
| Stacking (Slope / PI) | 22 | 76.61 ± 5.41 | 0.788 ± 0.136 | 0.609 ± 0.178 | — | — |
| Gradient Boosting | 24 | 79.39 ± 8.20 | 0.828 ± 0.048 | **0.642** ± 0.153 | 0.672 ± 0.225 | 0.628 ± 0.096 |
| Stacking (Delta-Cal.) | 68 | 80.95 ± 7.45 | 0.795 ± 0.129 | 0.633 ± 0.195 | 0.685 ± 0.214 | **0.634** ± 0.233 |
| Random Forest | 24 | 81.73 ± 6.13 | **0.861** ± 0.085 | 0.601 ± 0.210 | **0.730** ± 0.221 | 0.520 ± 0.204 |
| **XGBoost (Proposed)** | **24** | **82.49** ± 6.07 | 0.844 ± 0.077 | **0.642** ± 0.177 | 0.721 ± 0.195 | 0.583 ± 0.179 |

ᵃPublished subject-independent grouped evaluation metrics from [1] (Table 6) on the 53-subject BIDMC cohort.

![ROC and Confusion](fig3_roc_confusion.png)  
*Fig. 3. Pooled out-of-fold discrimination across all 690 unseen-subject windows: (a) ROC curves for the three 24-feature tree ensembles, and (b) XGBoost confusion matrix demonstrating 90.7% specificity (412/454) and 82.46% pooled accuracy (569/690).*

![Model Comparison](fig4_model_comparison.png)  
*Fig. 4. Cross-model comparison under patient-disjoint `GroupKFold`: (a) five-fold mean accuracy and ROC-AUC relative to the prior unseen-subject baseline [1], and (b) fold-by-fold accuracy trajectories across held-out patient partitions.*

XGBoost trained on the 24 normalized physiological biomarkers achieves the highest overall accuracy of 82.49% (± 6.07%), outperforming the 68.03% unseen-subject baseline in [1] by 14.46 percentage points, with a mean ROC-AUC of 0.844 (± 0.077), F1-score of 0.642 (± 0.177), precision of 0.721 (± 0.195), and recall of 0.583 (± 0.179). Pooled across all 690 out-of-fold predictions (Fig. 3), XGBoost attains 0.856 ROC-AUC, 90.7% specificity (412/454 normal windows), 66.5% sensitivity (157/236 abnormal windows), and 82.46% pooled accuracy. Random Forest ranks second in accuracy (81.73% ± 6.13%) and achieves the strongest ranking discrimination (mean ROC-AUC 0.861 ± 0.085, pooled ROC-AUC 0.872), whereas Gradient Boosting achieves 79.39% accuracy with the lowest inter-fold ROC-AUC variance (0.828 ± 0.048) and matches XGBoost's 0.642 F1-score.

Notably, both expanded feature-engineering variants underperform the compact 24-feature baseline. Subtracting a patient's opening window $\mathbf{f}_0$ (68 delta features) reduces accuracy to 80.95% (ROC-AUC 0.795): in short 8-min ICU recordings, $\mathbf{f}_0$ may itself occur during an unstable episode, propagating reference noise into every subsequent window while doubling dimensionality on 690 samples. Similarly, incorporating unnormalized raw-PPG perfusion index and short-window HR slopes (22 features) drops accuracy to 76.61% (ROC-AUC 0.788), confirming that raw AC/DC ratios remain sensitive to inter-patient sensor coupling differences.

### B. Controlled Ablations: Leakage, Normalization, and Modalities
To rigorously isolate the mechanisms driving generalization, Table V and Fig. 6 present three controlled ablation studies on our exact 46-subject cohort:

1. *Random Segment Splitting vs. Patient-Disjoint `GroupKFold`:* Evaluating our identical 24-feature matrix under five-fold stratified random window shuffling (`StratifiedKFold`) inflates apparent accuracy to 91.74% (RF), 91.88% (GB), and 91.01% (XGBoost), with ROC-AUC $\ge 0.960$. Enforcing strict patient-disjoint `GroupKFold` removes segment-overlap leakage and reveals an 8.52-to-12.49-point drop—confirming inside our own pipeline why random window splits cannot measure clinical deployment readiness, while showing far less collapse than the 28.63-point drop in [1].
2. *Impact of Per-Subject $z$-Score Normalization:* Removing recording-level $z$-score normalization under identical `GroupKFold` splits degrades XGBoost from 82.49% accuracy / 0.844 ROC-AUC to 80.27% accuracy / 0.785 ROC-AUC (-0.059 AUC) and reduces Random Forest F1 from 0.601 to 0.539 (-0.062 F1). Standardizing amplitudes per subject suppresses patient-specific DC offsets and sensor gain before tree splitting.
3. *Modality Contribution Analysis:* Single-modality models yield substantially lower discrimination under `GroupKFold` (XGBoost ROC-AUC: RESP-only 0.666, ECG-only 0.706, PPG-only 0.753). Combining ECG, PPG, and PTT (20 features) raises XGBoost accuracy to 81.50% (0.773 ROC-AUC). Appending the 4 respiratory descriptors yields a +0.071 ROC-AUC gain for XGBoost (0.773 → 0.844) and +0.074 ROC-AUC for Random Forest (0.787 → 0.861), directly reflecting the clinical role of tachypnea ($\text{RR} > 20$) in (2).

**TABLE V — CONTROLLED ABLATION STUDIES ON LEAKAGE, NORMALIZATION, AND MODALITY CONTRIBUTION**

| Ablation Study | Condition | XGB Acc. (%) | XGB AUC | XGB F1 | RF Acc. (%) | RF AUC | RF F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Validation Protocol | Random Split (Leaky `StratifiedKFold`) | 91.01 ± 2.27 | 0.961 | 0.862 | 91.74 ± 2.36 | 0.960 | 0.871 |
| Validation Protocol | Patient-Disjoint (`GroupKFold`) | 82.49 ± 6.07 | 0.844 | 0.642 | 81.73 ± 6.13 | 0.861 | 0.601 |
| Signal Normalization | Raw Waveforms (No $z$-score) | 80.27 ± 3.87 | 0.785 | 0.594 | 80.34 ± 5.04 | 0.834 | 0.539 |
| Signal Normalization | Per-Subject $z$-Scored (Proposed) | **82.49** ± 6.07 | **0.844** | **0.642** | **81.73** ± 6.13 | **0.861** | **0.601** |
| Modality Contribution | RESP only (4 features) | 65.01 ± 11.79 | 0.666 | 0.443 | 66.55 ± 7.45 | 0.640 | 0.415 |
| Modality Contribution | ECG only (11 features) | 73.41 ± 10.39 | 0.706 | 0.556 | 71.57 ± 10.31 | 0.725 | 0.503 |
| Modality Contribution | PPG only (7 features) | 78.80 ± 7.40 | 0.753 | 0.558 | 82.99 ± 7.36 | 0.783 | 0.614 |
| Modality Contribution | ECG + PPG + PTT (20 features) | 81.50 ± 7.68 | 0.773 | 0.628 | 79.81 ± 7.05 | 0.787 | 0.535 |
| Modality Contribution | **All Multimodal (24 features)** | **82.49** ± 6.07 | **0.844** | **0.642** | **81.73** ± 6.13 | **0.861** | **0.601** |

![Ablation Studies](fig6_ablation_leakage.png)  
*Fig. 6. Empirical ablations on the 46-subject BIDMC cohort: (a) performance inflation under random window splitting versus honest `GroupKFold` evaluation, (b) ROC-AUC gain from per-subject $z$-score normalization, and (c) multimodal ROC-AUC superiority over unimodal and dual-modal subsets.*

### C. Physiological Interpretability
Fold-averaged gain importance across XGBoost (Fig. 5) confirms that classification decisions align with physiological alarm criteria in (2). PPG mean heart rate ranks highest ($0.235 \pm 0.031$), followed by dominant respiratory frequency ($0.104 \pm 0.036$), respiratory skewness ($0.055 \pm 0.013$), ECG line length ($0.053 \pm 0.034$), ECG pNN50 ($0.040 \pm 0.027$), ECG skewness ($0.036 \pm 0.013$), ECG maximum heart rate ($0.036 \pm 0.019$), and ECG mean heart rate ($0.034 \pm 0.017$). Random Forest exhibits a highly consistent ranking led by PPG mean heart rate (0.248), ECG mean heart rate (0.093), ECG minimum heart rate (0.085), and dominant respiratory frequency (0.084). This transparent alignment between top split features and bedside triage physiology allows clinicians to audit alert drivers directly.

![Feature Importance](fig5_feature_importance.png)  
*Fig. 5. Top ten physiological biomarkers ranked by five-fold mean gain importance in XGBoost (error bars show ±1 standard deviation).*

### D. Fold-Level Variance and DANN Failure Analysis
Table VI and Fig. 4(b) examine fold-by-fold stability. While XGBoost achieves 85.9%–87.4% accuracy (up to 0.934 ROC-AUC) on Folds 2, 3, and 5, performance dips to 71.1% accuracy (0.779 ROC-AUC) on Fold 4, where held-out patients exhibit subtler hypoxemia ($\text{SpO}_2 < 90\%$) and borderline tachypnea that alter cardiac pulse morphology less overtly than tachycardia.

**TABLE VI — PER-FOLD SUBJECT-INDEPENDENT ACCURACY (%) AND ROC-AUC**

| Model | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| XGBoost Acc. | 81.3 | 86.7 | 85.9 | 71.1 | 87.4 |
| XGBoost AUC | 0.929 | 0.744 | 0.835 | 0.779 | 0.934 |
| RF Acc. | 75.3 | 85.9 | 85.9 | 73.3 | 88.1 |
| RF AUC | 0.854 | 0.759 | 0.932 | 0.780 | 0.980 |
| GB Acc. | 74.0 | 83.7 | 85.9 | 65.9 | 87.4 |
| GB AUC | 0.846 | 0.786 | 0.861 | 0.758 | 0.888 |
| DANN Acc. | 54.7 | 58.5 | 84.4 | 61.5 | 66.7 |
| DANN AUC | 0.558 | 0.638 | 0.888 | 0.281 | 0.680 |

In contrast, *SubjectInvariantCardioNet* (1D-CNN + GRL) behaves erratically—scoring 84.44% accuracy (0.888 ROC-AUC, 0.811 F1) on Fold 3 yet collapsing across Folds 1, 2, 4, and 5 to average 65.16% accuracy and 0.381 F1. Three concrete bottlenecks explain this collapse:
1. *Sample-to-Parameter Mismatch:* Each fold provides roughly 552 training windows across 36–37 subjects, which is insufficient to regularize three convolutional blocks alongside a 54-way adversarial discriminator.
2. *Imbalance Oscillation:* Under unweighted binary cross-entropy and full-batch updates on a 65.8% normal cohort, predictions oscillate between majority-class collapse (Fold 5 recall 0.034) and over-flagging (Fold 1 recall 0.964).
3. *Early Gradient Interference:* Without self-supervised pretraining, reversing domain gradients early in training destabilizes convolutional filters before robust QRS and pulse representations can form.

### E. Computational Footprint and Edge Feasibility
Table VII benchmarks runtime efficiency against Singh and Dehalwar [1]. Executed on a standard CPU without GPU acceleration, our 24-feature extraction plus XGBoost inference processes a 48-s multimodal window in 7.95 ms end-to-end (1.129 ms for XGBoost inference alone) with a serialized model footprint of 162.2 KB (653.7 KB for Random Forest). This represents a roughly $3.1\times$ latency reduction and $27\times$ storage reduction compared with the GPU-based deep network in [1] (4.31 MB, ~25 ms on an NVIDIA RTX A5000 GPU), demonstrating immediate suitability for low-power bedside monitors and edge microcontrollers.

**TABLE VII — COMPUTATIONAL FOOTPRINT COMPARISON**

| Model | Model Size | Latency / 48-s Win. | Runtime Hardware |
| :--- | :---: | :---: | :--- |
| Singh & Dehalwar [1] | 4.31 MB | ~25 ms | RTX A5000 GPU |
| Random Forest (24 feat.) | 653.7 KB | — | Standard CPU |
| **XGBoost (24 feat.)** | **162.2 KB** | **7.95 ms (1.13 ms clf.)** | **Standard CPU** |

### F. Limitations and Methodological Boundaries
Four boundaries qualify this work. First, our audited cohort retains 46 of 53 BIDMC subjects over 8-min ICU recordings; external multi-hour validation on MIMIC-IV and ambulatory wearable cohorts is needed to verify broader generalization. Second, weak labels reflect acute numeric threshold breaches over $[t, t + 30\text{ s}]$ rather than prospective long-horizon forecasting or adjudicated clinical diagnoses. Third, recording-level $z$-score standardization assumes an initial calibration buffer; real-time streaming deployment should replace global $\mu_c, \sigma_c$ with causal rolling normalization. Fourth, PTT was approximated via index-aligned peak differences, which can introduce occasional beat-offset noise if single beats are missed; robust R-to-foot matching could further tighten PTT accuracy.

---

## V. CONCLUSION AND FUTURE WORK

Random segment-level splits obscure biometric memorization in continuous physiological monitoring. Evaluating 690 multimodal windows across 46 audited BIDMC ICU patients under strict five-fold patient-disjoint `GroupKFold` cross-validation, we demonstrated that 24 per-subject $z$-scored physiological biomarkers paired with regularized tree ensembles outperform both the prior deep-learning unseen-subject benchmark and an end-to-end adversarial 1D-CNN trained from scratch. XGBoost improved unseen-subject accuracy to 82.49% (+14.46 percentage points over Singh and Dehalwar [1]) with 0.844 ROC-AUC (0.856 pooled) and 90.7% specificity while executing in 7.95 ms on CPU, and Random Forest achieved 0.861 mean ROC-AUC (0.872 pooled). Controlled ablations confirmed that per-subject normalization and multimodal ECG–PPG–RESP fusion drive these gains, while feature importance aligned directly with clinical heart-rate and respiratory triggers. Future work will explore causal online normalization, larger multi-center cohorts such as MIMIC-IV, and self-supervised pretraining coupled with focal loss to stabilize domain-adversarial networks.

---

## ACKNOWLEDGMENT

The authors thank the contributors of the PhysioNet BIDMC PPG and Respiration Dataset for making synchronized ICU waveform and numeric recordings publicly available for reproducible research.

---

## REFERENCES

[1] K. Singh and V. Dehalwar, "Real-time cardiovascular disease prediction using multimodal wearable signals and an interpretable deep learning framework for pervasive healthcare," *Smart Health*, vol. 41, Art. no. 100677, 2026, doi: 10.1016/j.smhl.2026.100677.  
[2] J. Yu, S. Park, S. H. Kwon, K. H. Cho, and H. Lee, "AI-based stroke disease prediction system using ECG and PPG bio-signals," *IEEE Access*, vol. 10, pp. 43623–43638, 2022, doi: 10.1109/ACCESS.2022.3169284.  
[3] M. A. F. Pimentel, A. E. W. Johnson, P. H. Charlton, D. Birrenkott, P. J. Watkinson, L. Tarassenko, and D. A. Clifton, "Toward a robust estimation of respiratory rate from pulse oximeters," *IEEE Trans. Biomed. Eng.*, vol. 64, no. 8, pp. 1914–1923, Aug. 2017, doi: 10.1109/TBME.2016.2613124.  
[4] A. John, H. Wang, B. Cardiff, K. K. Parhi, and D. John, "Multimodal fusion for robust respiratory rate estimation in wearable sensing," *Inf. Fusion*, vol. 123, Art. no. 103253, 2025, doi: 10.1016/j.inffus.2025.103253.  
[5] J. Zhu, H. Liu, X. Liu, C. Chen, and M. Shu, "Cardiovascular disease detection based on deep learning and multi-modal data fusion," *Biomed. Signal Process. Control*, vol. 99, Art. no. 106882, 2025, doi: 10.1016/j.bspc.2024.106882.  
[6] H. Hasan, M. A. Hossain, and M. A. Rahman, "An ensemble based lightweight deep learning model for the prediction of cardiovascular diseases from electrocardiogram images," *Eng. Appl. Artif. Intell.*, vol. 141, Art. no. 109782, 2025, doi: 10.1016/j.engappai.2024.109782.  
[7] P. de Chazal, M. O'Dwyer, and R. B. Reilly, "Automatic classification of heartbeats using ECG morphology and heartbeat interval features," *IEEE Trans. Biomed. Eng.*, vol. 51, no. 7, pp. 1196–1206, Jul. 2004, doi: 10.1109/TBME.2004.827359.  
[8] E. J. da S. Luz, W. R. Schwartz, G. Cámara-Chávez, and D. Menotti, "ECG-based heartbeat classification for arrhythmia detection: A survey," *Comput. Methods Programs Biomed.*, vol. 127, pp. 144–164, Apr. 2016.  
[9] M. Ganeshkumar, V. Ravi, V. Sowmya, E. A. Gopalakrishnan, and K. P. Soman, "Explainable deep learning-based approach for multilabel classification of electrocardiogram," *IEEE Trans. Eng. Manag.*, vol. 70, no. 8, pp. 2787–2799, Aug. 2023, doi: 10.1109/TEM.2021.3104751.  
[10] H. Narotamo, M. Dias, R. Santos, A. V. Carreiro, H. Gamboa, and M. Silveira, "Deep learning for ECG classification: A comparative study of 1D and 2D representations and multimodal fusion approaches," *Biomed. Signal Process. Control*, vol. 93, Art. no. 106141, 2024, doi: 10.1016/j.bspc.2024.106141.  
[11] Y. M. Ayano, F. Schwenker, B. D. Dufera, T. G. Debelee, and Y. G. Ejegu, "Interpretable hybrid multichannel deep learning model for heart disease classification using 12-lead ECG signal," *IEEE Access*, vol. 12, pp. 94055–94080, 2024, doi: 10.1109/ACCESS.2024.3421641.  
[12] A. Mondal, M. S. Manikandan, and R. B. Pachori, "Automatic ECG signal quality determination using CNN with optimal hyperparameters for quality-aware deep ECG analysis systems," *IEEE Sensors J.*, vol. 24, no. 11, pp. 17825–17833, Jun. 2024, doi: 10.1109/JSEN.2024.3382720.  
[13] P. Pal and M. Mahadevappa, "Adaptive multidimensional dual attentive DCNN for detecting cardiac morbidities using fused ECG-PPG signals," *IEEE Trans. Artif. Intell.*, vol. 4, no. 5, pp. 1225–1235, Oct. 2023, doi: 10.1109/TAI.2022.3184656.  
[14] H. Y. Lu, X. M. Feng, and J. Zhang, "Early detection of cardiorespiratory complications and training monitoring using wearable ECG sensors and CNN," *BMC Med. Inform. Decis. Mak.*, vol. 24, no. 1, 2024, doi: 10.1186/s12911-024-02599-9.  
[15] L. Breiman, "Random forests," *Mach. Learn.*, vol. 45, no. 1, pp. 5–32, Oct. 2001.  
[16] J. H. Friedman, "Greedy function approximation: A gradient boosting machine," *Ann. Stat.*, vol. 29, no. 5, pp. 1189–1232, Oct. 2001.  
[17] T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in *Proc. 22nd ACM SIGKDD Int. Conf. Knowl. Discov. Data Min.*, Aug. 2016, pp. 785–794.  
[18] J. Botros, F. Mourad-Chehade, and D. Laplanche, "Explainable multimodal data fusion framework for heart failure detection: Integrating CNN and XGBoost," *Biomed. Signal Process. Control*, vol. 100, Art. no. 106997, 2025, doi: 10.1016/j.bspc.2024.106997.  
[19] M. N. Islam *et al.*, "Predictis: An IoT and machine learning-based system to predict risk level of cardio-vascular diseases," *BMC Health Serv. Res.*, vol. 23, no. 1, 2023, doi: 10.1186/s12913-023-09104-4.  
[20] N. Nissa, S. Jamwal, and M. Neshat, "A technical comparative heart disease prediction framework using boosting ensemble techniques," *Computation*, vol. 12, no. 1, Art. no. 15, 2024, doi: 10.3390/computation12010015.  
[21] P. Chakraborty, B. K. Sarkar, M. Mundher Adnan, S. Srikanth, and S. M. Sundaram, "A post-processing ensemble machine learning approach for prediction and classification of cardiovascular disease," in *Proc. ICDCOT*, 2024, doi: 10.1109/ICDCOT61034.2024.10515740.  
[22] S. Anbazhagan, S. S. Ranganathan, M. Alagarsamy, and R. Kuppusamy, "A comprehensive hybrid model for early detection of cardiovascular diseases using integrated CardioXGBoost and long short-term memory networks," *Biomed. Signal Process. Control*, vol. 95, Art. no. 106281, 2024, doi: 10.1016/j.bspc.2024.106281.  
[23] P. Jain, R. Gupta, A. Joshi, and A. Kuzmin, "Enhanced cardiovascular diagnostics using wearable ECG and bioimpedance monitoring with LightGBM classifier," *Biosens. Bioelectron. X*, vol. 24, Art. no. 100617, 2025, doi: 10.1016/j.biosx.2025.100617.  
[24] Y. Ganin *et al.*, "Domain-adversarial training of neural networks," *J. Mach. Learn. Res.*, vol. 17, no. 59, pp. 1–35, 2016.  
[25] Task Force of the European Society of Cardiology and the North American Society of Pacing and Electrophysiology, "Heart rate variability: Standards of measurement, physiological interpretation, and clinical use," *Circulation*, vol. 93, no. 5, pp. 1043–1065, Mar. 1996.
