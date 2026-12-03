GITA Autonomous College, Bhubaneswar
Department of Computer Science & Engineering – AI & AIML
Format for Submission of Research Project Abstract
(B.Tech 7th Semester Project)

Title of the Proposed Research Project
Subject-Independent Cardiovascular Abnormality Detection Using Invariant Multimodal Biomarkers and Gradient-Boosted Ensembles

Student Details
Name | Roll No | Registration No. | Contact No.
1.
2.
3.
4.

Branch: B.Tech CSE-AI/AIML
Semester: 7th Semester

1. Abstract
Continuous bedside monitoring in intensive care units relies on synchronized physiological waveforms, primarily the electrocardiogram (ECG), photoplethysmogram (PPG), and thoracic impedance respiration, to detect early cardiac or respiratory deterioration. Although modern machine learning models report impressive diagnostic performance on continuous clinical recordings, most studies evaluate algorithms using randomly shuffled signal segments. When overlapping windows from the same patient appear in both training and testing splits, classifiers memorize person-specific baselines—such as resting heart rate, QRS morphology, and optical sensor offsets—rather than learning generalizable signs of physiological distress. Consequently, prior multimodal research showed classification accuracy falling sharply from 96.66% under random segment splitting to 68.03% when tested on completely unseen subjects, creating a major reliability barrier for real-world hospital deployment. To address this cross-subject generalization gap, this project proposes a lightweight, subject-independent cardiovascular abnormality detection framework built on physiologically invariant multimodal biomarkers and regularized tree ensembles. Using 46 verified patient recordings from the PhysioNet Beth Israel Deaconess Medical Center (BIDMC) dataset after removing seven empty records, waveforms are standardized per subject via z-score normalization and segmented into 690 forty-eight-second windows labeled against bedside clinical alarm thresholds for tachycardia, bradycardia, hypoxemia, and tachypnea. From each window, we extract 24 invariant descriptors spanning heart rate variability (SDNN, RMSSD, pNN50), ECG and PPG morphology, pulse transit time coupling, and Fourier respiratory dynamics, and benchmark Extreme Gradient Boosting (XGBoost), Random Forest, and calibrated stacking ensembles against an end-to-end convolutional domain-adversarial neural network under strict five-fold patient-disjoint cross-validation. The proposed XGBoost framework achieves 82.49% mean unseen-subject accuracy, 0.844 ROC-AUC, and 90.7% specificity, outperforming the 68.03% baseline by 14.46 percentage points while Random Forest reaches 0.861 ROC-AUC. This interpretable, low-compute pipeline enables reliable bedside triage for newly admitted patients without prior personal calibration.

2. Keywords
Artificial Intelligence, Machine Learning, Cardiovascular Monitoring, Biomedical Signal Processing, Subject-Independent Validation, Gradient Boosting

3. Motivation / Novelty
Existing bedside deep learning monitors suffer severe accuracy drops on new patients because of biometric data leakage and small-cohort overfitting. Unlike parameter-heavy black-box neural networks that memorize patient baselines, our approach combines per-subject z-score standardization with 24 transparent, physiologically invariant biomarkers and regularized XGBoost under strict patient-disjoint validation. This improves unseen-patient accuracy by 14.46 percentage points over the prior baseline while remaining fast, interpretable, and practical for real-time hospital deployment.

4. Preliminary References
[1] K. Singh and V. Dehalwar, "Real-time cardiovascular disease prediction using multimodal wearable signals and an interpretable deep learning framework for pervasive healthcare," Smart Health, vol. 41, Art. no. 100677, 2026.
[2] M. A. F. Pimentel, A. E. W. Johnson, P. H. Charlton, D. Birrenkott, P. J. Watkinson, L. Tarassenko, and D. A. Clifton, "Toward a robust estimation of respiratory rate from pulse oximeters," IEEE Transactions on Biomedical Engineering, vol. 64, no. 8, pp. 1914–1923, Aug. 2017.
[3] Y. Ganin, E. Ustinova, H. Ajakan, P. Germain, H. Larochelle, F. Laviolette, M. Marchand, and V. Lempitsky, "Domain-adversarial training of neural networks," Journal of Machine Learning Research, vol. 17, no. 59, pp. 1–35, 2016.
[4] T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining (KDD), Aug. 2016, pp. 785–794.

Declaration
I/We declare that the proposed project is our original idea and has not been copied from any previously submitted project.

Student Signature(s): ______________________
Date: ______________________
