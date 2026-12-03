import os
import numpy as np
import pandas as pd
import scipy.signal as signal
from tqdm import tqdm

DATA_DIR = "bidmc_csv"

def extract_biomarkers(ecg, ppg, resp, fs=125):
    """Extract explicit physiological biomarkers invariant to patient identity."""
    # 1. ECG R-peak detection & Heart Rate Variability (HRV)
    peaks, _ = signal.find_peaks(ecg, distance=fs * 0.4, prominence=0.5)
    if len(peaks) > 2:
        rr_intervals = np.diff(peaks) / fs
        hrv_sdnn = np.std(rr_intervals)
        hrv_rmssd = np.sqrt(np.mean(np.square(np.diff(rr_intervals))))
    else:
        hrv_sdnn, hrv_rmssd = 0.0, 0.0
        
    # 2. PPG pulse foot detection & Pulse Transit Time (PTT)
    ppg_peaks, _ = signal.find_peaks(ppg, distance=fs * 0.4)
    if len(peaks) > 1 and len(ppg_peaks) > 1:
        min_len = min(len(peaks), len(ppg_peaks))
        ptt = np.mean(np.abs(ppg_peaks[:min_len] - peaks[:min_len])) / fs
    else:
        ptt = 0.0
    
    # 3. Dominant Respiration Frequency
    resp_fft = np.abs(np.fft.rfft(resp))
    freqs = np.fft.rfftfreq(len(resp), 1 / fs)
    if len(resp_fft) > 1:
        dominant_resp = freqs[np.argmax(resp_fft[1:]) + 1]
    else:
        dominant_resp = 0.2
    
    return np.array([hrv_sdnn, hrv_rmssd, ptt, dominant_resp], dtype=np.float32)

all_windows = []
all_biomarkers = []
all_labels = []
all_subjects = []

WINDOW_SIZE = 6000  # 48s @ 125 Hz
STRIDE = 3750       # 30s stride

print("Testing patient recordings processing...")
for pid in tqdm(range(1, 54)):
    sid = f"{pid:02d}"
    sig_path = os.path.join(DATA_DIR, f"bidmc_{sid}_Signals.csv")
    num_path = os.path.join(DATA_DIR, f"bidmc_{sid}_Numerics.csv")
    
    if not (os.path.exists(sig_path) and os.path.exists(num_path)):
        continue
        
    df_sig = pd.read_csv(sig_path)
    df_num = pd.read_csv(num_path)
    
    df_sig.columns = [c.strip() for c in df_sig.columns]
    df_num.columns = [c.strip() for c in df_num.columns]
    
    # Robust column resolution
    time_col = [c for c in df_num.columns if 'time' in c.lower()][0]
    hr_col = [c for c in df_num.columns if c.upper() == 'HR'][0]
    spo2_col = [c for c in df_num.columns if 'spo2' in c.lower()][0]
    resp_num_col = [c for c in df_num.columns if 'resp' in c.lower()][0]
    
    ecg = df_sig['II'].values if 'II' in df_sig.columns else df_sig.iloc[:, 1].values
    ppg = df_sig['PLETH'].values if 'PLETH' in df_sig.columns else df_sig.iloc[:, 2].values
    resp = df_sig['RESP'].values if 'RESP' in df_sig.columns else df_sig.iloc[:, 3].values
    
    # Handle NaNs if any
    ecg = np.nan_to_num(ecg)
    ppg = np.nan_to_num(ppg)
    resp = np.nan_to_num(resp)
    
    # Z-score normalization per modality
    ecg = (ecg - np.mean(ecg)) / (np.std(ecg) + 1e-8)
    ppg = (ppg - np.mean(ppg)) / (np.std(ppg) + 1e-8)
    resp = (resp - np.mean(resp)) / (np.std(resp) + 1e-8)
    
    total_len = len(ecg)
    for start in range(0, total_len - WINDOW_SIZE, STRIDE):
        w_ecg = ecg[start : start + WINDOW_SIZE]
        w_ppg = ppg[start : start + WINDOW_SIZE]
        w_resp = resp[start : start + WINDOW_SIZE]
        
        # Weak ground-truth label from Numerics in following 30s
        t_sec = int(start / 125)
        num_sub = df_num[(df_num[time_col] >= t_sec) & (df_num[time_col] <= t_sec + 30)]
        
        is_abnormal = 0
        if not num_sub.empty:
            hr_max = num_sub[hr_col].max()
            hr_min = num_sub[hr_col].min()
            spo2_min = num_sub[spo2_col].min()
            rr_max = num_sub[resp_num_col].max()
            if hr_max > 100 or hr_min < 50 or spo2_min < 90 or rr_max > 20:
                is_abnormal = 1
                
        bio = extract_biomarkers(w_ecg, w_ppg, w_resp)
        raw_tensor = np.stack([w_ecg, w_ppg, w_resp], axis=0)
        
        all_windows.append(raw_tensor)
        all_biomarkers.append(bio)
        all_labels.append(is_abnormal)
        all_subjects.append(pid)

print(f"Generated {len(all_labels)} windows across {len(set(all_subjects))} subjects.")
