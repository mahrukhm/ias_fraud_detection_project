"""
Static vs Adaptive fraud detection — comparison plot.
Loads results from saved files (no retraining).
"""
import numpy as np
import matplotlib.pyplot as plt

# Load the saved per-batch recall results.
static = np.load("static_recalls.npy")
adaptive = np.load("adaptive_recalls.npy")
batches = np.arange(1, len(static) + 1)

# Set up the figure with a comfortable size for the report.
plt.figure(figsize=(10, 6))

# Plot both lines with markers, so individual batches are visible.
plt.plot(batches, static, marker='o', linewidth=2,
         label=f'Static model (mean recall = {static.mean():.3f})',
         color='#E24B4A')
plt.plot(batches, adaptive, marker='o', linewidth=2,
         label=f'Adaptive model (mean recall = {adaptive.mean():.3f})',
         color='#1D9E75')

# Shade the area between them — this visually represents the gain from adapting.
plt.fill_between(batches, static, adaptive,
                 where=(adaptive >= static), alpha=0.15, color='#1D9E75',
                 label='Adaptive improvement')

# Labels and title.
plt.xlabel('Batch (time-ordered)', fontsize=12)
plt.ylabel('Fraud recall', fontsize=12)
plt.title('Static vs Adaptive Fraud Detection Over Time\n'
          'Adaptive model retrained on each incoming batch',
          fontsize=13)
plt.xticks(batches)
plt.ylim(0.5, 1.0)
plt.grid(True, alpha=0.3)
plt.legend(loc='lower right', fontsize=11)

# Save as a high-res image you can drop straight into your report.
plt.tight_layout()
plt.savefig('static_vs_adaptive.png', dpi=200, bbox_inches='tight')
plt.show()

print("Saved plot to static_vs_adaptive.png")