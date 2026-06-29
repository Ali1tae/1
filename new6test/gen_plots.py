"""Generate force stability comparison plots: Q1 on vs Q1 off."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# ============================================================
# Data
# ============================================================
forces = [200, 400, 600, 800, 1000]

# Q1 on (model_Q1_4000.pt)
q1_on = {
    'avg':    [0.873, 0.772, 0.701, 0.635, 0.582],
    '+X':     [0.877, 0.759, 0.698, 0.652, 0.581],
    '-X':     [0.860, 0.754, 0.672, 0.593, 0.533],
    '+Y':     [0.831, 0.738, 0.638, 0.568, 0.513],
    '-Y':     [0.903, 0.792, 0.745, 0.686, 0.640],
    '+Z':     [0.879, 0.816, 0.759, 0.696, 0.679],
    '-Z':     [0.888, 0.770, 0.691, 0.615, 0.543],
    'total_success': [470, 474, 470, 471, 470],  # sum of success across 5 rounds
}

# Q1 off (no Q1)
q1_off = {
    'avg':    [0.845, 0.746, 0.664, 0.591, 0.529],
    '+X':     [0.841, 0.755, 0.671, 0.596, 0.531],
    '-X':     [0.829, 0.709, 0.624, 0.554, 0.480],
    '+Y':     [0.807, 0.683, 0.580, 0.497, 0.428],
    '-Y':     [0.891, 0.789, 0.731, 0.662, 0.595],
    '+Z':     [0.856, 0.778, 0.703, 0.640, 0.610],
    '-Z':     [0.847, 0.760, 0.672, 0.594, 0.529],
    'total_success': [466, 469, 468, 468, 467],
}

# ============================================================
# Plot 1: Overall stability comparison (avg)
# ============================================================
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(forces, q1_on['avg'], 'o-', linewidth=2, markersize=8, label='Q1 ON', color='#2196F3')
ax.plot(forces, q1_off['avg'], 's--', linewidth=2, markersize=8, label='Q1 OFF', color='#FF5722')
ax.set_xlabel('Force rate', fontsize=14)
ax.set_ylabel('Stability Rate', fontsize=14)
ax.set_title('Overall Force Stability: Q1 ON vs Q1 OFF', fontsize=16)
ax.set_xticks(forces)
ax.set_ylim([0.4, 1.0])
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3)
for i, f in enumerate(forces):
    ax.annotate(f"{q1_on['avg'][i]:.3f}", (f, q1_on['avg'][i]),
                textcoords="offset points", xytext=(0, 10), ha='center', fontsize=9, color='#2196F3')
    ax.annotate(f"{q1_off['avg'][i]:.3f}", (f, q1_off['avg'][i]),
                textcoords="offset points", xytext=(0, -15), ha='center', fontsize=9, color='#FF5722')
plt.tight_layout()
plt.savefig('plot1_overall_comparison.png', dpi=150)
plt.close()
print("Saved: plot1_overall_comparison.png")

# ============================================================
# Plot 2: Per-direction comparison (6 subplots)
# ============================================================
directions = ['+X', '-X', '+Y', '-Y', '+Z', '-Z']
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
axes = axes.flatten()
for idx, d in enumerate(directions):
    ax = axes[idx]
    ax.plot(forces, q1_on[d], 'o-', linewidth=2, markersize=7, label='Q1 ON', color='#2196F3')
    ax.plot(forces, q1_off[d], 's--', linewidth=2, markersize=7, label='Q1 OFF', color='#FF5722')
    ax.set_xlabel('Force Rate', fontsize=11)
    ax.set_ylabel('Stability Rate', fontsize=11)
    ax.set_title(f'Direction: {d}', fontsize=13)
    ax.set_xticks(forces)
    ax.set_ylim([0.3, 1.0])
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('plot2_per_direction.png', dpi=150)
plt.close()
print("Saved: plot2_per_direction.png")

# ============================================================
# Plot 3: Total success count comparison
# ============================================================
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(forces, q1_on['total_success'], 'o-', linewidth=2, markersize=8, label='Q1 ON', color='#2196F3')
ax.plot(forces, q1_off['total_success'], 's--', linewidth=2, markersize=8, label='Q1 OFF', color='#FF5722')
ax.set_xlabel('Force (N)', fontsize=14)
ax.set_ylabel('Total Successful Grasps', fontsize=14)
ax.set_title('Grasp Success Count: Q1 ON vs Q1 OFF\n(verify baseline consistency)', fontsize=15)
ax.set_xticks(forces)
ax.set_ylim([440, 490])
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3)
for i, f in enumerate(forces):
    ax.annotate(f"{q1_on['total_success'][i]}", (f, q1_on['total_success'][i]),
                textcoords="offset points", xytext=(0, 8), ha='center', fontsize=9, color='#2196F3')
    ax.annotate(f"{q1_off['total_success'][i]}", (f, q1_off['total_success'][i]),
                textcoords="offset points", xytext=(0, -15), ha='center', fontsize=9, color='#FF5722')
plt.tight_layout()
plt.savefig('plot3_success_count.png', dpi=150)
plt.close()
print("Saved: plot3_success_count.png")

# ============================================================
# Print summary table
# ============================================================
print("\n" + "=" * 70)
print("Summary Table: Average Stability Rate")
print("=" * 70)
print(f"{'Force (N)':<12} {'Q1 ON':<12} {'Q1 OFF':<12} {'Diff':<12} {'Improvement':<12}")
print("-" * 60)
for i, f in enumerate(forces):
    diff = q1_on['avg'][i] - q1_off['avg'][i]
    print(f"{f:<12} {q1_on['avg'][i]:<12.3f} {q1_off['avg'][i]:<12.3f} {diff:<+12.3f} {diff/q1_off['avg'][i]*100:<+11.1f}%")

print("\n" + "=" * 70)
print("Grasp Success Count (should be ~similar)")
print("=" * 70)
print(f"{'Force (N)':<12} {'Q1 ON':<12} {'Q1 OFF':<12} {'Diff':<12}")
print("-" * 48)
for i, f in enumerate(forces):
    diff = q1_on['total_success'][i] - q1_off['total_success'][i]
    print(f"{f:<12} {q1_on['total_success'][i]:<12} {q1_off['total_success'][i]:<12} {diff:<+12}")
