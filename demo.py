"""
IAS Fraud Detection - Live Demo
Loads pre-trained models and pre-computed results.
No retraining required.
"""
import numpy as np
import matplotlib.pyplot as plt
import joblib

# Load pre-computed results (milliseconds, not minutes)
static = np.load("static_recalls.npy")
adaptive = np.load("adaptive_recalls.npy")
baseline_model = joblib.load("baseline_model.pkl")
adaptive_model = joblib.load("adaptive_model.pkl")

# Print the headline result
print("=" * 60)
print("ADAPTIVE FRAUD DETECTION - RESULTS SUMMARY")
print("=" * 60)
print(f"\nStatic baseline mean recall  : {static.mean():.3f}")
print(f"Adaptive model mean recall   : {adaptive.mean():.3f}")
print(f"Absolute improvement         : {(adaptive.mean() - static.mean())*100:.1f} percentage points")
print(f"\nPer-batch breakdown:")
print(f"{'Batch':>6} {'Static':>10} {'Adaptive':>10} {'Gain':>10}")
for i, (s, a) in enumerate(zip(static, adaptive), 1):
    print(f"{i:>6} {s:>10.3f} {a:>10.3f} {(a-s)*100:>9.1f}pp")

# Show the comparison plot
batches = np.arange(1, len(static) + 1)
plt.figure(figsize=(10, 6))
plt.plot(batches, static, marker='o', linewidth=2, color='#E24B4A',
         label=f'Static model (mean recall = {static.mean():.3f})')
plt.plot(batches, adaptive, marker='o', linewidth=2, color='#1D9E75',
         label=f'Adaptive model (mean recall = {adaptive.mean():.3f})')
plt.fill_between(batches, static, adaptive,
                 where=(adaptive >= static), alpha=0.15, color='#1D9E75',
                 label='Adaptive improvement')
plt.xlabel('Batch (time-ordered)', fontsize=12)
plt.ylabel('Fraud recall', fontsize=12)
plt.title('Static vs Adaptive Fraud Detection Over Time', fontsize=13)
plt.xticks(batches)
plt.ylim(0.5, 1.0)
plt.grid(True, alpha=0.3)
plt.legend(loc='lower right', fontsize=11)
plt.tight_layout()
plt.show()