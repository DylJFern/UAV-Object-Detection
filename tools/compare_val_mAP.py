import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# Base directory for validation results
base_dir = "runs/detect"

# Find all folders starting with "val_"
val_folders = [f for f in os.listdir(base_dir) if f.startswith("val_") and os.path.isdir(os.path.join(base_dir, f))]

# Dictionaries to hold data: model_name -> {class: value}
maps50 = {}
maps50_95 = {}

for folder in val_folders:
    model_name = folder.replace("val_", "")  # Extract model name
    csv_file = os.path.join(base_dir, folder, f"mAPs_{model_name}.csv")
    if os.path.exists(csv_file):
        df = pd.read_csv(csv_file)
        # Expect CSV with columns: Class,mAP50,mAP50-95
        if 'Class' in df.columns:
            df_indexed = df.set_index('Class')
            # extract per-class mAP50-95 (exclude overall 'all')
            per_class95 = {c: float(v) for c, v in df_indexed['mAP50-95'].to_dict().items() if c != 'all'}
            # extract per-class mAP50 if present
            if 'mAP50' in df_indexed.columns:
                per_class50 = {c: (float(v) if v != '' else np.nan) for c, v in df_indexed['mAP50'].to_dict().items() if c != 'all'}
            else:
                per_class50 = {c: np.nan for c in per_class95.keys()}

            maps50_95[model_name] = per_class95
            maps50[model_name] = per_class50

            # calculate average mAP across classes
            avg95 = sum(per_class95.values()) / len(per_class95) if per_class95 else np.nan
            avg50 = sum(v for v in per_class50.values() if not np.isnan(v)) / len([v for v in per_class50.values() if not np.isnan(v)]) if per_class50 else np.nan
            per_class95['average'] = avg95
            per_class50['average'] = avg50

if not maps50_95:
    print("No valid CSV files found under runs/detect/val_*")
    raise SystemExit(0)

# Build DataFrames: rows=models, columns=classes
df_50_95 = pd.DataFrame.from_dict(maps50_95, orient='index')
df_50 = pd.DataFrame.from_dict(maps50, orient='index')

# Ensure same column order
classes = list(df_50_95.columns)
models = list(df_50_95.index)

# Plot grouped horizontal bar charts: left=mAP50-95, right=mAP50

num_models = len(models)
y = np.arange(len(classes))
height = 0.8 / max(1, num_models)

# choose a clear categorical palette for models
palette = sns.color_palette("tab10", n_colors=max(3, num_models))

fig, axes = plt.subplots(1, 2, figsize=(14, max(6, len(classes) * 0.5)), sharey=True)

# Left: mAP50-95
for i, model in enumerate(models):
    vals = df_50_95.loc[model, classes].values
    axes[0].barh(y + i * height, vals, height=height, label=model, color=palette[i % len(palette)], edgecolor='k', alpha=0.9)
axes[0].set_yticks(y + height * (num_models - 1) / 2)
axes[0].set_yticklabels(classes)
axes[0].invert_yaxis()
axes[0].set_xlabel('mAP50-95')
axes[0].set_title('mAP50-95 (per class)')
axes[0].legend()

# Right: mAP50
for i, model in enumerate(models):
    vals = df_50.loc[model, classes].values
    axes[1].barh(y + i * height, vals, height=height, label=model, color=palette[i % len(palette)], edgecolor='k', alpha=0.9)
axes[1].set_xlabel('mAP50')
axes[1].set_title('mAP50 (per class)')

plt.tight_layout()
plt.savefig('tools/comparison_barh_both.png', dpi=300)
plt.show()