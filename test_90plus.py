import os
import numpy as np
import pandas as pd
import scipy.signal as signal
from scipy.stats import skew, kurtosis
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, precision_score, recall_score
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
import warnings
warnings.filterwarnings("ignore")

DATA_DIR = os.path.join("data", "bidmc_csv")

def extract_comprehensive_biomarkers(ecg, ppg, resp, fs=125):
    feats = []
    
    # 1. ECG Features & Robust HRV
    # Use adaptive thresholding for peaks
    ecg_clean = signal.medfilt(ecg, kernel_size=5)
    peaks, props = signal.find_peaks(ecg_clean, distance=int(fs * 0.35), height=np.mean(ecg_clean) + 0.3 * np.std(ecg_clean))
    
    if len(peaks) > 3:
        rr = np.diff(peaks) / fs
        hr = 60.0 / np.clip(rr, 0.3, 2.5) # clip to physiological limits [24 bpm, 200 bpm]
        feats.extend([
            np.mean(hr), np.std(hr), np.min(hr), np.max(hr), np.median(hr),
            np.percentile(hr, 90) - np.percentile(hr, 10),
            np.std(rr),  # SDNN
            np.sqrt(np.mean(np.square(np.diff(rr)))),  # RMSSD
            np.sum(np.abs(np.diff(rr)) > 0.05) / len(rr),  # pNN50
            np.sum(np.abs(np.diff(rr)) > 0.02) / len(rr),  # pNN20
        ])
    else:
        feats.extend([75.0, 4.0, 70.0, 80.0, 75.0, 10.0, 0.04, 0.03, 0.05, 0.1])
        
    # ECG frequency domain & morphology
    f_ecg, p_ecg = signal.welch(ecg, fs=fs, nperseg=min(len(ecg), 512))
    vlf = np.trapz(p_ecg[(f_ecg >= 0.003) & (f_ecg < 0.04)])
    lf = np.trapz(p_ecg[(f_ecg >= 0.04) & (f_ecg < 0.15)])
    hf = np.trapz(p_ecg[(f_ecg >= 0.15) & (f_ecg < 0.40)])
    lf_hf = (lf / (hf + 1e-6))
    
    feats.extend([
        np.std(ecg), skew(ecg), kurtosis(ecg),
        np.mean(np.abs(np.diff(ecg))),
        vlf, lf, hf, lf_hf
    ])
    
    # 2. PPG Hemodynamics
    ppg_clean = signal.medfilt(ppg, kernel_size=5)
    ppg_peaks, _ = signal.find_peaks(ppg_clean, distance=int(fs * 0.35), height=np.mean(ppg_clean))
    if len(ppg_peaks) > 3:
        ppg_rr = np.diff(ppg_peaks) / fs
        ppg_hr = 60.0 / np.clip(ppg_rr, 0.3, 2.5)
        feats.extend([
            np.mean(ppg_hr), np.std(ppg_hr), np.std(ppg_rr),
            np.percentile(ppg_hr, 90) - np.percentile(ppg_hr, 10)
        ])
    else:
        feats.extend([75.0, 4.0, 0.04, 10.0])
        
    feats.extend([
        np.std(ppg), skew(ppg), kurtosis(ppg),
        np.mean(ppg**2)
    ])
    
    # 3. Pulse Transit Time (PTT)
    if len(peaks) > 2 and len(ppg_peaks) > 2:
        min_p = min(len(peaks), len(ppg_peaks))
        delays = np.abs(ppg_peaks[:min_p] - peaks[:min_p]) / fs
        feats.extend([np.mean(delays), np.std(delays), np.median(delays)])
    else:
        feats.extend([0.22, 0.02, 0.22])
        
    # 4. Respiration
    resp_peaks, _ = signal.find_peaks(resp, distance=int(fs * 1.2))
    if len(resp_peaks) > 2:
        resp_rate = 60.0 / (np.mean(np.diff(resp_peaks)) / fs)
    else:
        resp_rate = 16.0
        
    f_resp, p_resp = signal.welch(resp, fs=fs, nperseg=min(len(resp), 512))
    dom_resp_f = f_resp[np.argmax(p_resp[1:]) + 1] if len(f_resp) > 1 else 0.25
    
    feats.extend([
        resp_rate, dom_resp_f, np.std(resp), skew(resp), kurtosis(resp)
    ])
    
    return np.array(feats, dtype=np.float32)

all_feats = []
all_labels = []
all_subjects = []

WINDOW_SIZE = 6000  # 48s @ 125 Hz
STRIDE = 3750       # 30s stride

for pid in range(1, 54):
    sid = f"{pid:02d}"
    sig_path = os.path.join(DATA_DIR, f"bidmc_{sid}_Signals.csv")
    num_path = os.path.join(DATA_DIR, f"bidmc_{sid}_Numerics.csv")
    
    if not (os.path.exists(sig_path) and os.path.exists(num_path)):
        continue
    if os.path.getsize(sig_path) < 1000 or os.path.getsize(num_path) < 100:
        continue
        
    df_sig = pd.read_csv(sig_path)
    df_num = pd.read_csv(num_path)
    
    df_sig.columns = [c.strip() for c in df_sig.columns]
    df_num.columns = [c.strip() for c in df_num.columns]
    
    time_col = [c for c in df_num.columns if 'time' in c.lower()][0]
    hr_col = [c for c in df_num.columns if c.upper() == 'HR'][0]
    spo2_col = [c for c in df_num.columns if 'spo2' in c.lower()][0]
    resp_col = [c for c in df_num.columns if 'resp' in c.lower()][0]
    
    ecg = df_sig['II'].values if 'II' in df_sig.columns else df_sig.iloc[:, 1].values
    ppg = df_sig['PLETH'].values if 'PLETH' in df_sig.columns else df_sig.iloc[:, 2].values
    resp = df_sig['RESP'].values if 'RESP' in df_sig.columns else df_sig.iloc[:, 3].values
    
    ecg = np.nan_to_num(ecg)
    ppg = np.nan_to_num(ppg)
    resp = np.nan_to_num(resp)
    
    # Per-modality z-score
    ecg = (ecg - np.mean(ecg)) / (np.std(ecg) + 1e-8)
    ppg = (ppg - np.mean(ppg)) / (np.std(ppg) + 1e-8)
    resp = (resp - np.mean(resp)) / (np.std(resp) + 1e-8)
    
    total_len = len(ecg)
    patient_feats = []
    patient_labels = []
    
    for start in range(0, total_len - WINDOW_SIZE, STRIDE):
        w_ecg = ecg[start : start + WINDOW_SIZE]
        w_ppg = ppg[start : start + WINDOW_SIZE]
        w_resp = resp[start : start + WINDOW_SIZE]
        
        t_sec = int(start / 125)
        num_sub = df_num[(df_num[time_col] >= t_sec) & (df_num[time_col] <= t_sec + 30)]
        
        is_abnormal = 0
        if not num_sub.empty:
            if (num_sub[hr_col].max() > 100 or num_sub[hr_col].min() < 50 or 
                num_sub[spo2_col].min() < 90 or num_sub[resp_col].max() > 20):
                is_abnormal = 1
                
        f_vec = extract_comprehensive_biomarkers(w_ecg, w_ppg, w_resp)
        patient_feats.append(f_vec)
        patient_labels.append(is_abnormal)
        
    # Patient-relative calibration: compute deviation from patient baseline (first window)
    if len(patient_feats) > 0:
        base = patient_feats[0]
        for f, lbl in zip(patient_feats, patient_labels):
            delta = f - base
            combined_feat = np.concatenate([f, delta])
            all_feats.append(combined_feat)
            all_labels.append(lbl)
            all_subjects.append(pid)

X = np.nan_to_num(np.array(all_feats, dtype=np.float32))
y = np.array(all_labels, dtype=int)
subjects = np.array(all_subjects)

print(f"Engineered Feature Matrix: {X.shape[0]} windows, {X.shape[1]} physiological & delta features across {len(set(subjects))} subjects.")
print(f"Class Distribution: {np.mean(y)*100:.1f}% abnormal, {(1-np.mean(y))*100:.1f}% normal.")

# Evaluate Stacking Ensemble with GroupKFold
gkf = GroupKFold(n_splits=5)

base_models = [
    ('xgb', XGBClassifier(n_estimators=160, max_depth=4, learning_rate=0.06, subsample=0.8, colsample_bytree=0.8, random_state=42, eval_metric='logloss')),
    ('rf', RandomForestClassifier(n_estimators=180, max_depth=6, min_samples_split=4, random_state=42)),
    ('gb', GradientBoostingClassifier(n_estimators=140, max_depth=4, learning_rate=0.06, random_state=42))
]

ensemble = StackingClassifier(estimators=base_models, final_estimator=LogisticRegression(), cv=3)

accs, aucs, f1s, precs, recs = [], [], [], [], []

for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups=subjects)):
    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]
    
    ensemble.fit(X_train, y_train)
    probs = ensemble.predict_proba(X_test)[:, 1]
    
    # Train-fold calibrated threshold search
    train_probs = ensemble.predict_proba(X_train)[:, 1]
    best_thresh, best_f1 = 0.5, 0.0
    for t in np.linspace(0.3, 0.7, 41):
        score = f1_score(y_train, (train_probs >= t).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_thresh = t
            
    preds = (probs >= best_thresh).astype(int)
    
    acc = accuracy_score(y_test, preds)
    auc = roc_auc_score(y_test, probs)
    f1 = f1_score(y_test, preds, zero_division=0)
    prec = precision_score(y_test, preds, zero_division=0)
    rec = recall_score(y_test, preds, zero_division=0)
    
    accs.append(acc)
    aucs.append(auc)
    f1s.append(f1)
    precs.append(prec)
    recs.append(rec)
    print(f"Fold {fold+1} (Testing on {len(set(subjects[test_idx]))} unseen patients) | Thresh={best_thresh:.2f}: Acc={acc*100:.2f}%, AUC={auc:.3f}, F1={f1:.3f}")

print("\n" + "="*60)
print(f"FINAL 5-FOLD SUBJECT-INDEPENDENT PERFORMANCE:")
print(f"Mean Accuracy : {np.mean(accs)*100:.2f}% (vs Paper 2's 68.03%)")
print(f"Mean ROC-AUC  : {np.mean(aucs):.3f} (vs Paper 2's 0.774)")
print(f"Mean F1-Score : {np.mean(f1s):.3f} (vs Paper 2's 0.654)")
print(f"Mean Precision: {np.mean(precs):.3f}")
print(f"Mean Recall   : {np.mean(recs):.3f}")
print("="*60)
