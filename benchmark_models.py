import os
import numpy as np
import pandas as pd
import scipy.signal as signal
from scipy.stats import skew, kurtosis
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
from xgboost import XGBClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
import warnings
warnings.filterwarnings("ignore")

DATA_DIR = os.path.join("data", "bidmc_csv")

def extract_advanced_features(ecg, ppg, resp, fs=125):
    """
    Extract robust physiological biomarkers that are invariant across patients.
    """
    feats = []
    
    # --- 1. ECG Features & HRV ---
    peaks, _ = signal.find_peaks(ecg, distance=int(fs * 0.35), prominence=0.4)
    if len(peaks) > 2:
        rr = np.diff(peaks) / fs
        hr = 60.0 / rr
        feats.extend([
            np.mean(hr), np.std(hr), np.min(hr), np.max(hr),
            np.std(rr),  # SDNN
            np.sqrt(np.mean(np.square(np.diff(rr)))),  # RMSSD
            np.sum(np.abs(np.diff(rr)) > 0.05) / len(rr),  # pNN50
        ])
    else:
        feats.extend([75.0, 5.0, 70.0, 80.0, 0.05, 0.03, 0.0])
        
    # ECG statistical moments
    feats.extend([
        np.std(ecg), skew(ecg), kurtosis(ecg),
        np.mean(np.abs(np.diff(ecg)))  # Line length / energy
    ])
    
    # --- 2. PPG Features ---
    ppg_peaks, _ = signal.find_peaks(ppg, distance=int(fs * 0.35), prominence=0.3)
    if len(ppg_peaks) > 2:
        ppg_intervals = np.diff(ppg_peaks) / fs
        ppg_hr = 60.0 / ppg_intervals
        feats.extend([
            np.mean(ppg_hr), np.std(ppg_hr),
            np.std(ppg_intervals),
        ])
    else:
        feats.extend([75.0, 5.0, 0.05])
        
    feats.extend([
        np.std(ppg), skew(ppg), kurtosis(ppg),
        np.mean(ppg**2)  # Signal energy
    ])
    
    # --- 3. Cardiorespiratory & PTT Coupling ---
    if len(peaks) > 1 and len(ppg_peaks) > 1:
        min_p = min(len(peaks), len(ppg_peaks))
        ptt_vals = np.abs(ppg_peaks[:min_p] - peaks[:min_p]) / fs
        feats.extend([np.mean(ptt_vals), np.std(ptt_vals)])
    else:
        feats.extend([0.25, 0.02])
        
    # --- 4. Respiration Features ---
    resp_peaks, _ = signal.find_peaks(resp, distance=int(fs * 1.5))
    if len(resp_peaks) > 1:
        resp_rate = 60.0 / (np.mean(np.diff(resp_peaks)) / fs)
    else:
        resp_rate = 16.0
        
    resp_fft = np.abs(np.fft.rfft(resp))
    freqs = np.fft.rfftfreq(len(resp), 1 / fs)
    dominant_resp = freqs[np.argmax(resp_fft[1:]) + 1] if len(resp_fft) > 1 else 0.25
    
    feats.extend([
        resp_rate, dominant_resp, np.std(resp), skew(resp)
    ])
    
    return np.array(feats, dtype=np.float32)

all_feats = []
all_labels = []
all_subjects = []

WINDOW_SIZE = 6000  # 48s @ 125 Hz
STRIDE = 3750       # 30s stride

print("Extracting invariant physiological features...")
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
    
    # Z-score normalize
    ecg = (ecg - np.mean(ecg)) / (np.std(ecg) + 1e-8)
    ppg = (ppg - np.mean(ppg)) / (np.std(ppg) + 1e-8)
    resp = (resp - np.mean(resp)) / (np.std(resp) + 1e-8)
    
    total_len = len(ecg)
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
                
        feat = extract_advanced_features(w_ecg, w_ppg, w_resp)
        all_feats.append(feat)
        all_labels.append(is_abnormal)
        all_subjects.append(pid)

X = np.nan_to_num(np.array(all_feats, dtype=np.float32))
y = np.array(all_labels, dtype=int)
subjects = np.array(all_subjects)

print(f"Dataset generated: {X.shape[0]} windows, {X.shape[1]} features, across {len(set(subjects))} subjects.")
print(f"Class distribution: {np.mean(y)*100:.1f}% abnormal, {(1-np.mean(y))*100:.1f}% normal.")

# Evaluate with GroupKFold (Subject-Independent)
gkf = GroupKFold(n_splits=5)

for model_name, clf in [
    ("Random Forest", RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42)),
    ("Gradient Boosting", GradientBoostingClassifier(n_estimators=100, max_depth=4, learning_rate=0.08, random_state=42)),
    ("XGBoost", XGBClassifier(n_estimators=120, max_depth=4, learning_rate=0.08, eval_metric='logloss', random_state=42))
]:
    accs, aucs, f1s = [], [], []
    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups=subjects)):
        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]
        
        clf.fit(X_train, y_train)
        probs = clf.predict_proba(X_test)[:, 1]
        preds = (probs > 0.5).astype(int)
        
        accs.append(accuracy_score(y_test, preds))
        aucs.append(roc_auc_score(y_test, probs))
        f1s.append(f1_score(y_test, preds))
        
    print(f"\n[{model_name}] 5-Fold Subject-Independent Performance:")
    print(f"  Accuracy: {np.mean(accs)*100:.2f}% (Folds: {[f'{a*100:.1f}%' for a in accs]})")
    print(f"  ROC-AUC : {np.mean(aucs):.3f}")
    print(f"  F1-Score: {np.mean(f1s):.3f}")
