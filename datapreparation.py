import os
import pandas as pd
from sklearn.model_selection import StratifiedKFold

main_dir = "data/Chest_XRay"  # Replace with your dataset path
classes = ['Normal', 'Viral Pneumonia', 'COVID']

metadata = pd.DataFrame(columns=["Name", "Path", "Label"])

for label in classes:
    folder_path = os.path.join(main_dir, label, "images")
    if not os.path.exists(folder_path):
        print(f"Folder not found: {folder_path}")
        continue

    images = os.listdir(folder_path)
    print(f"{label}: {len(images)} images found")

    for img in images:
        metadata = pd.concat([metadata, pd.DataFrame({
            "Name": [img],
            "Path": [os.path.join(folder_path, img)],
            "Label": [label]
        })], ignore_index=True)

print(f"Total images collected: {len(metadata)}")
print(metadata['Label'].value_counts())

# Encode labels
metadata['Label_num'] = metadata['Label'].astype('category').cat.codes

# 5-fold split
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for fold, (train_idx, val_idx) in enumerate(skf.split(metadata, metadata['Label_num'])):
    train_df = metadata.iloc[train_idx]
    val_df = metadata.iloc[val_idx]

    os.makedirs("data/CSVs", exist_ok=True)
    train_df.to_csv(f"data/CSVs/fold_{fold}_train.csv", index=False)
    val_df.to_csv(f"data/CSVs/fold_{fold}_val.csv", index=False)
