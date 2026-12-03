import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
})

fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8), dpi=300)

# Panel (a): Leakage Gap (Random Split vs GroupKFold)
ax = axes[0]
models = ["RF", "GB", "XGBoost"]
random_acc = [91.74, 91.88, 91.01]
disjoint_acc = [81.73, 79.39, 82.49]
x = np.arange(len(models))
w = 0.34
b1 = ax.bar(x - w/2, random_acc, w, label="Random Split (Leaky)", color="#94a3b8", edgecolor="#334155", linewidth=0.7)
b2 = ax.bar(x + w/2, disjoint_acc, w, label="GroupKFold (Unseen)", color="#1d4ed8", edgecolor="#1e3a8a", linewidth=0.7)
ax.axhline(68.03, color="#dc2626", linestyle="--", linewidth=1.2, label="Singh & Dehalwar (68.03%)")
for bar in b1:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8, f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=7.8)
for bar in b2:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8, f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1e3a8a")
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.set_ylim(55, 102)
ax.set_ylabel("Accuracy (%)")
ax.set_title("(a) Segment-Leakage vs. Subject-Disjoint", fontsize=10, fontweight="bold")
ax.legend(fontsize=7.3, loc="lower right", frameon=True)
ax.grid(axis="y", linestyle=":", alpha=0.5)

# Panel (b): Z-Score Normalization Effect (ROC-AUC under GroupKFold)
ax = axes[1]
raw_auc = [0.834, 0.800, 0.785]
norm_auc = [0.861, 0.828, 0.844]
b3 = ax.bar(x - w/2, raw_auc, w, label="Raw Signal (No Z-Score)", color="#cbd5e1", edgecolor="#475569", linewidth=0.7)
b4 = ax.bar(x + w/2, norm_auc, w, label="Per-Subject Z-Score", color="#0f766e", edgecolor="#134e4a", linewidth=0.7)
for bar in b3:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.008, f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=7.8)
for bar in b4:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.008, f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#134e4a")
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.set_ylim(0.65, 0.94)
ax.set_ylabel("Mean 5-Fold ROC-AUC")
ax.set_title("(b) Impact of Per-Subject Normalization", fontsize=10, fontweight="bold")
ax.legend(fontsize=7.5, loc="lower right", frameon=True)
ax.grid(axis="y", linestyle=":", alpha=0.5)

# Panel (c): Modality Ablation (XGBoost ROC-AUC & Accuracy)
ax = axes[2]
mods = ["RESP\n(4)", "ECG\n(11)", "PPG\n(7)", "ECG+PPG\n+PTT (20)", "All\n(24)"]
xgb_aucs = [0.666, 0.706, 0.753, 0.773, 0.844]
rf_aucs = [0.640, 0.725, 0.783, 0.787, 0.861]
xm = np.arange(len(mods))
b5 = ax.bar(xm - w/2, xgb_aucs, w, label="XGBoost AUC", color="#1d4ed8", edgecolor="#1e3a8a", linewidth=0.7)
b6 = ax.bar(xm + w/2, rf_aucs, w, label="Random Forest AUC", color="#d97706", edgecolor="#92400e", linewidth=0.7)
for bar in b5:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.008, f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=7.3)
for bar in b6:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.008, f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=7.3)
ax.set_xticks(xm)
ax.set_xticklabels(mods, fontsize=8)
ax.set_ylim(0.55, 0.94)
ax.set_ylabel("Mean 5-Fold ROC-AUC")
ax.set_title("(c) Modality Contribution Ablation", fontsize=10, fontweight="bold")
ax.legend(fontsize=7.5, loc="upper left", frameon=True)
ax.grid(axis="y", linestyle=":", alpha=0.5)

plt.tight_layout(pad=1.2)
plt.savefig("fig6_ablation_leakage.png", dpi=300, bbox_inches="tight")
print("Saved fig6_ablation_leakage.png successfully.")
