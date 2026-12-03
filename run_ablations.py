import os
import time
import pickle
import numpy as np
import pandas as pd
import scipy.signal as signal
from scipy.stats import skew, kurtosis, wilcoxon
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
)
from xgboost import XGBClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
import warnings

warnings.filterwarnings("ignore")

DATA_DIR = os.path.join("data", "bidmc_csv")
WINDOW_SIZE = 6000  # 48 s @ 125 Hz
STRIDE = 3750       # 30 s stride


def extract_advanced_features(ecg, ppg, resp, fs=125):
    """Extract 24 physiological biomarkers across ECG, PPG, PTT, and Respiration."""
    feats = []

    # 1. ECG Features & HRV (11)
    peaks, _ = signal.find_peaks(ecg, distance=int(fs * 0.35), prominence=0.4)
    if len(peaks) > 2:
        rr = np.diff(peaks) / fs
        hr = 60.0 / rr
        feats.extend([
            np.mean(hr), np.std(hr), np.min(hr), np.max(hr),
            np.std(rr),                                   # SDNN
            np.sqrt(np.mean(np.square(np.diff(rr)))),     # RMSSD
            np.sum(np.abs(np.diff(rr)) > 0.05) / len(rr)  # pNN50
        ])
    else:
        feats.extend([75.0, 5.0, 70.0, 80.0, 0.05, 0.03, 0.0])

    feats.extend([
        np.std(ecg), skew(ecg), kurtosis(ecg),
        np.mean(np.abs(np.diff(ecg)))
    ])

    # 2. PPG Hemodynamics & Morphology (7)
    ppg_peaks, _ = signal.find_peaks(ppg, distance=int(fs * 0.35), prominence=0.3)
    if len(ppg_peaks) > 2:
        ppg_intervals = np.diff(ppg_peaks) / fs
        ppg_hr = 60.0 / ppg_intervals
        feats.extend([
            np.mean(ppg_hr), np.std(ppg_hr), np.std(ppg_intervals)
        ])
    else:
        feats.extend([75.0, 5.0, 0.05])

    feats.extend([
        np.std(ppg), skew(ppg), kurtosis(ppg), np.mean(ppg ** 2)
    ])

    # 3. Cardiorespiratory Coupling via PTT (2)
    if len(peaks) > 1 and len(ppg_peaks) > 1:
        min_p = min(len(peaks), len(ppg_peaks))
        ptt_vals = np.abs(ppg_peaks[:min_p] - peaks[:min_p]) / fs
        feats.extend([np.mean(ptt_vals), np.std(ptt_vals)])
    else:
        feats.extend([0.25, 0.02])

    # 4. Respiration Dynamics (4)
    resp_peaks, _ = signal.find_peaks(resp, distance=int(fs * 1.5))
    if len(resp_peaks) > 1:
        resp_rate = 60.0 / (np.mean(np.diff(resp_peaks)) / fs)
    else:
        resp_rate = 16.0

    resp_fft = np.abs(np.fft.rfft(resp))
    freqs = np.fft.rfftfreq(len(resp), 1 / fs)
    dominant_resp = freqs[np.argmax(resp_fft[1:]) + 1] if len(resp_fft) > 1 else 0.25

    feats.extend([resp_rate, dominant_resp, np.std(resp), skew(resp)])
    return np.array(feats, dtype=np.float32)


def load_dataset(normalize=True):
    all_feats, all_labels, all_subjects = [], [], []
    sample_windows = []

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

        time_col = [c for c in df_num.columns if "time" in c.lower()][0]
        hr_col = [c for c in df_num.columns if c.upper() == "HR"][0]
        spo2_col = [c for c in df_num.columns if "spo2" in c.lower()][0]
        resp_col = [c for c in df_num.columns if "resp" in c.lower()][0]

        ecg = np.nan_to_num(df_sig["II"].values if "II" in df_sig.columns else df_sig.iloc[:, 1].values)
        ppg = np.nan_to_num(df_sig["PLETH"].values if "PLETH" in df_sig.columns else df_sig.iloc[:, 2].values)
        resp = np.nan_to_num(df_sig["RESP"].values if "RESP" in df_sig.columns else df_sig.iloc[:, 3].values)

        if normalize:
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
                if (
                    num_sub[hr_col].max() > 100
                    or num_sub[hr_col].min() < 50
                    or num_sub[spo2_col].min() < 90
                    or num_sub[resp_col].max() > 20
                ):
                    is_abnormal = 1

            feat = extract_advanced_features(w_ecg, w_ppg, w_resp)
            all_feats.append(feat)
            all_labels.append(is_abnormal)
            all_subjects.append(pid)
            if len(sample_windows) < 50:
                sample_windows.append((w_ecg, w_ppg, w_resp))

    X = np.nan_to_num(np.array(all_feats, dtype=np.float32))
    y = np.array(all_labels, dtype=int)
    subjects = np.array(all_subjects)
    return X, y, subjects, sample_windows


def get_models():
    return [
        ("Random Forest", lambda: RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42)),
        ("Gradient Boosting", lambda: GradientBoostingClassifier(n_estimators=100, max_depth=4, learning_rate=0.08, random_state=42)),
        ("XGBoost", lambda: XGBClassifier(n_estimators=120, max_depth=4, learning_rate=0.08, eval_metric="logloss", random_state=42)),
    ]


def evaluate_cv(X, y, subjects, splitter, use_groups=True):
    results = {}
    for name, clf_fn in get_models():
        accs, aucs, f1s, precs, recs, specs = [], [], [], [], [], []
        oof_probs = np.zeros(len(y))
        splits = splitter.split(X, y, groups=subjects) if use_groups else splitter.split(X, y)
        for train_idx, test_idx in splits:
            clf = clf_fn()
            clf.fit(X[train_idx], y[train_idx])
            probs = clf.predict_proba(X[test_idx])[:, 1]
            preds = (probs > 0.5).astype(int)
            oof_probs[test_idx] = probs

            accs.append(accuracy_score(y[test_idx], preds))
            aucs.append(roc_auc_score(y[test_idx], probs))
            f1s.append(f1_score(y[test_idx], preds, zero_division=0))
            precs.append(precision_score(y[test_idx], preds, zero_division=0))
            recs.append(recall_score(y[test_idx], preds, zero_division=0))
            tn, fp, fn, tp = confusion_matrix(y[test_idx], preds, labels=[0, 1]).ravel()
            specs.append(tn / (tn + fp) if (tn + fp) > 0 else 0.0)

        oof_preds = (oof_probs > 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, oof_preds, labels=[0, 1]).ravel()
        results[name] = {
            "acc_mean": np.mean(accs) * 100,
            "acc_std": np.std(accs) * 100,
            "auc_mean": np.mean(aucs),
            "auc_std": np.std(aucs),
            "f1_mean": np.mean(f1s),
            "f1_std": np.std(f1s),
            "prec_mean": np.mean(precs),
            "rec_mean": np.mean(recs),
            "spec_mean": np.mean(specs) * 100,
            "pooled_acc": accuracy_score(y, oof_preds) * 100,
            "pooled_auc": roc_auc_score(y, oof_probs),
            "pooled_spec": tn / (tn + fp) * 100,
            "pooled_sens": tp / (tp + fn) * 100,
            "fold_accs": accs,
            "fold_aucs": aucs,
        }
    return results


def main():
    print("Loading normalized dataset...")
    X_norm, y, subjects, sample_windows = load_dataset(normalize=True)
    print(f"Normalized dataset: {X_norm.shape}, subjects={len(set(subjects))}, abnormal={y.sum()}/{len(y)} ({y.mean()*100:.2f}%)")

    print("\nLoading unnormalized (raw) dataset...")
    X_raw, y_raw, subjects_raw, _ = load_dataset(normalize=False)

    gkf = GroupKFold(n_splits=5)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    print("\n=== CHECK 1: RANDOM WINDOW SPLIT (LEAKY) VS. SUBJECT-DISJOINT GROUPKFOLD ===")
    res_leaky = evaluate_cv(X_norm, y, subjects, skf, use_groups=False)
    res_disjoint = evaluate_cv(X_norm, y, subjects, gkf, use_groups=True)
    for m in ["Random Forest", "Gradient Boosting", "XGBoost"]:
        r_l, r_d = res_leaky[m], res_disjoint[m]
        print(
            f"{m:18s} | Random Split: Acc={r_l['acc_mean']:.2f}%±{r_l['acc_std']:.2f}%, AUC={r_l['auc_mean']:.3f}, F1={r_l['f1_mean']:.3f}"
            f" || GroupKFold: Acc={r_d['acc_mean']:.2f}%±{r_d['acc_std']:.2f}%, AUC={r_d['auc_mean']:.3f}, F1={r_d['f1_mean']:.3f}, Spec={r_d['spec_mean']:.1f}%"
        )

    print("\n=== CHECK 2: WITHOUT Z-SCORE VS. WITH PER-SUBJECT Z-SCORE (GROUPKFOLD) ===")
    res_no_z = evaluate_cv(X_raw, y_raw, subjects_raw, gkf, use_groups=True)
    for m in ["Random Forest", "Gradient Boosting", "XGBoost"]:
        r_nz, r_z = res_no_z[m], res_disjoint[m]
        print(
            f"{m:18s} | Raw (No Z): Acc={r_nz['acc_mean']:.2f}%±{r_nz['acc_std']:.2f}%, AUC={r_nz['auc_mean']:.3f}, F1={r_nz['f1_mean']:.3f}"
            f" || Z-Scored: Acc={r_z['acc_mean']:.2f}%±{r_z['acc_std']:.2f}%, AUC={r_z['auc_mean']:.3f}, F1={r_z['f1_mean']:.3f}"
        )

    print("\n=== CHECK 3: MODALITY ABLATION (GROUPKFOLD, Z-SCORED) ===")
    # Feature slices in extract_advanced_features:
    # 0:11 -> ECG (11), 11:18 -> PPG (7), 18:20 -> PTT (2), 20:24 -> RESP (4)
    modalities = {
        "ECG only (11)": slice(0, 11),
        "PPG only (7)": slice(11, 18),
        "RESP only (4)": slice(20, 24),
        "ECG+PPG+PTT (20)": slice(0, 20),
        "All Multimodal (24)": slice(0, 24),
    }
    for label, sl in modalities.items():
        res_mod = evaluate_cv(X_norm[:, sl], y, subjects, gkf, use_groups=True)
        xgb_r = res_mod["XGBoost"]
        rf_r = res_mod["Random Forest"]
        print(
            f"{label:20s} | XGB: Acc={xgb_r['acc_mean']:.2f}%±{xgb_r['acc_std']:.2f}%, AUC={xgb_r['auc_mean']:.3f}, F1={xgb_r['f1_mean']:.3f}"
            f" | RF: Acc={rf_r['acc_mean']:.2f}%, AUC={rf_r['auc_mean']:.3f}"
        )

    print("\n=== CHECK 4: CPU LATENCY & MODEL SIZE FOOTPRINT ===")
    xgb_clf = XGBClassifier(n_estimators=120, max_depth=4, learning_rate=0.08, eval_metric="logloss", random_state=42)
    xgb_clf.fit(X_norm, y)
    rf_clf = RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42)
    rf_clf.fit(X_norm, y)

    # Measure per-window feature extraction + inference time over 50 windows (warm-up + timed)
    _ = extract_advanced_features(*sample_windows[0])
    t0 = time.perf_counter()
    for w_ecg, w_ppg, w_resp in sample_windows:
        f = extract_advanced_features(w_ecg, w_ppg, w_resp).reshape(1, -1)
        _ = xgb_clf.predict_proba(f)
    t1 = time.perf_counter()
    feat_xgb_ms = ((t1 - t0) / len(sample_windows)) * 1000.0

    # Measure pure model inference time
    t2 = time.perf_counter()
    for i in range(500):
        _ = xgb_clf.predict_proba(X_norm[i % len(X_norm) : (i % len(X_norm)) + 1])
    t3 = time.perf_counter()
    xgb_only_ms = ((t3 - t2) / 500.0) * 1000.0

    xgb_bytes = len(pickle.dumps(xgb_clf))
    rf_bytes = len(pickle.dumps(rf_clf))
    print(f"End-to-End CPU Latency (Feature Extraction + XGBoost per 48-s window): {feat_xgb_ms:.2f} ms")
    print(f"XGBoost Inference-Only CPU Latency: {xgb_only_ms:.3f} ms")
    print(f"Serialized Model Footprint: XGBoost={xgb_bytes/1024:.1f} KB, Random Forest={rf_bytes/1024:.1f} KB")


if __name__ == "__main__":
    main()
