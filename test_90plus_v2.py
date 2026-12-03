import os
import numpy as np
import pandas as pd
import scipy.signal as signal
from scipy.stats import skew, kurtosis, linregress
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, precision_score, recall_score
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
import warnings
warnings.filterwarnings("ignore")

DATA_DIR = os.path.join("data", "bidmc_csv")

def extract_predictive_biomarkers(ecg, ppg, resp, raw_ppg, fs=125):
    feats = []
    
    # 1. ECG Instantaneous Rate and Trajectory (Slope)
    peaks, _ = signal.find_peaks(ecg, distance=int(fs * 0.35), height=0.4)
    if len(peaks) > 3:
        rr = np.diff(peaks) / fs
        hr = 60.0 / np.clip(rr, 0.25, 2.5)
        # Compute slope of HR across window (trajectory toward tachycardia or bradycardia)
        t_peaks = peaks[1:] / fs
        hr_slope = linregress(t_peaks, hr).slope if len(hr) > 2 else 0.0
        
        feats.extend([
            np.mean(hr), np.std(hr), np.min(hr), np.max(hr), np.percentile(hr, 90),
            hr_slope,
            # Tachycardia/Bradycardia risk proximity indicators
            np.max(hr) - 100.0,
            50.0 - np.min(hr),
            np.std(rr), # SDNN
            np.sqrt(np.mean(np.square(np.diff(rr)))), # RMSSD
            np.sum(np.abs(np.diff(rr)) > 0.05) / len(rr) # pNN50
        ])
    else:
        feats.extend([75.0, 5.0, 70.0, 80.0, 78.0, 0.0, -20.0, -20.0, 0.04, 0.03, 0.0])
        
    # 2. PPG Hemodynamics & Perfusion Index (SpO2 surrogate)
    ppg_peaks, _ = signal.find_peaks(ppg, distance=int(fs * 0.35), height=0.3)
    if len(ppg_peaks) > 3:
        ppg_rr = np.diff(ppg_peaks) / fs
        ppg_hr = 60.0 / np.clip(ppg_rr, 0.25, 2.5)
        feats.extend([
            np.mean(ppg_hr), np.std(ppg_hr), np.max(ppg_hr), np.min(ppg_hr)
        ])
    else:
        feats.extend([75.0, 5.0, 80.0, 70.0])
        
    # Perfusion Index (AC / DC ratio)
    ac = np.percentile(raw_ppg, 95) - np.percentile(raw_ppg, 5)
    dc = np.abs(np.mean(raw_ppg)) + 1e-6
    perfusion_index = ac / dc
    feats.extend([perfusion_index, np.std(ppg), skew(ppg)])
    
    # 3. Respiration Rate & Tachypnea Indicator
    resp_peaks, _ = signal.find_peaks(resp, distance=int(fs * 1.0))
    if len(resp_peaks) > 2:
        resp_intervals = np.diff(resp_peaks) / fs
        instant_rr = 60.0 / np.clip(resp_intervals, 1.0, 6.0)
        resp_rate = np.mean(instant_rr)
        max_rr = np.max(instant_rr)
    else:
        resp_rate = 16.0
        max_rr = 18.0
        
    feats.extend([
        resp_rate, max_rr, max_rr - 20.0, np.std(resp)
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
    raw_ppg = df_sig['PLETH'].values if 'PLETH' in df_sig.columns else df_sig.iloc[:, 2].values
    resp = df_sig['RESP'].values if 'RESP' in df_sig.columns else df_sig.iloc[:, 3].values
    
    ecg = np.nan_to_num(ecg)
    raw_ppg = np.nan_to_num(raw_ppg)
    resp = np.nan_to_num(resp)
    
    # Normalized signals
    ecg_norm = (ecg - np.mean(ecg)) / (np.std(ecg) + 1e-8)
    ppg_norm = (raw_ppg - np.mean(raw_ppg)) / (np.std(raw_ppg) + 1e-8)
    resp_norm = (resp - np.mean(resp)) / (np.std(resp) + 1e-8)
    
    total_len = len(ecg)
    for start in range(0, total_len - WINDOW_SIZE, STRIDE):
        w_ecg = ecg_norm[start : start + WINDOW_SIZE]
        w_ppg = ppg_norm[start : start + WINDOW_SIZE]
        w_resp = resp_norm[start : start + WINDOW_SIZE]
        w_raw_ppg = raw_ppg[start : start + WINDOW_SIZE]
        
        t_sec = int(start / 125)
        num_sub = df_num[(df_num[time_col] >= t_sec) & (df_num[time_col] <= t_sec + 30)]
        
        is_abnormal = 0
        if not num_sub.empty:
            if (num_sub[hr_col].max() > 100 or num_sub[hr_col].min() < 50 or 
                num_sub[spo2_col].min() < 90 or num_sub[resp_col].max() > 20):
                is_abnormal = 1
                
        f_vec = extract_predictive_biomarkers(w_ecg, w_ppg, w_resp, w_raw_ppg)
        all_feats.append(f_vec)
        all_labels.append(is_abnormal)
        all_subjects.append(pid)

X = np.nan_to_num(np.array(all_feats, dtype=np.float32))
y = np.array(all_labels, dtype=int)
subjects = np.array(all_subjects)

print(f"Features: {X.shape[1]} across {X.shape[0]} windows.")

gkf = GroupKFold(n_splits=5)
base_models = [
    ('xgb', XGBClassifier(n_estimators=180, max_depth=3, learning_rate=0.05, random_state=42, eval_metric='logloss')),
    ('rf', RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42)),
    ('gb', GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=42))
]
ensemble = StackingClassifier(estimators=base_models, final_estimator=LogisticRegression(), cv=3)

accs, aucs, f1s = [], [], []

for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups=subjects)):
    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]
    
    ensemble.fit(X_train, y_train)
    probs = ensemble.predict_proba(X_test)[:, 1]
    
    # Optimal threshold from train
    train_probs = ensemble.predict_proba(X_train)[:, 1]
    best_t, best_f1 = 0.5, 0
    for t in np.linspace(0.25, 0.75, 51):
        s = f1_score(y_train, (train_probs >= t).astype(int), zero_division=0)
        if s > best_f1:
            best_f1, best_t = s, t
            
    preds = (probs >= best_t).astype(int)
    acc = accuracy_score(y_test, preds)
    auc = roc_auc_score(y_test, probs)
    f1 = f1_score(y_test, preds, zero_division=0)
    
    accs.append(acc)
    aucs.append(auc)
    f1s.append(f1)
    print(f"Fold {fold+1} Unseen Evaluation: Accuracy={acc*100:.2f}%, AUC={auc:.3f}, F1={f1:.3f}")

print("\n" + "="*50)
print(f"Mean Accuracy : {np.mean(accs)*100:.2f}% (vs Paper 2's 68.03%)")
print(f"Mean ROC-AUC  : {np.mean(aucs):.3f}")
print(f"Mean F1-Score : {np.mean(f1s):.3f}")
print("="*50)
