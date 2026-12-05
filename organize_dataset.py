
import pandas as pd
import os
import shutil

from sklearn.model_selection import StratifiedGroupKFold

# ================= PATHS =================

image_dir1 = "D:\HAM dataset\HAM10000_images_part_1"
image_dir2 = "D:\HAM dataset\HAM10000_images_part_2"

metadata_path = "D:\HAM dataset\HAM10000_metadata.csv"

# New folder to avoid mixing old dataset files
output_dir = "D:/data/processed_dataset_v2"

# ================= LOAD CSV =================

df = pd.read_csv(metadata_path)

print("CSV loaded successfully!")
print("Total images:", len(df))

# Check required columns
print("Checking columns...")

required_columns = ["image_id", "dx", "lesion_id"]

for col in required_columns:
    if col not in df.columns:
        raise ValueError("Missing column: " + col)

# Treat missing lesion IDs as individual images
df["group_id"] = df["lesion_id"].fillna(df["image_id"])

# ================= FIRST SPLIT =================
# 80% remaining data and 20% test data

split1 = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_val_index, test_index = next(
    split1.split(df, df["dx"], groups=df["group_id"])
)

train_val_df = df.iloc[train_val_index].copy()
test_df = df.iloc[test_index].copy()

# ================= SECOND SPLIT =================
# 80% of remaining data for training
# 20% of remaining data for validation

split2 = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=21
)

train_index, val_index = next(
    split2.split(
        train_val_df,
        train_val_df["dx"],
        groups=train_val_df["group_id"]
    )
)

train_df = train_val_df.iloc[train_index].copy()
val_df = train_val_df.iloc[val_index].copy()

# ================= CREATE FOLDERS =================

for folder in ["train", "val", "test"]:

    for label in df["dx"].unique():

        path = os.path.join(output_dir, folder, label)

        os.makedirs(path, exist_ok=True)

# ================= FIND IMAGES =================

def find_image(img_id):

    filename = img_id + ".jpg"

    path1 = os.path.join(image_dir1, filename)
    path2 = os.path.join(image_dir2, filename)

    if os.path.exists(path1):
        return path1

    if os.path.exists(path2):
        return path2

    return None

# ================= COPY IMAGES =================

def copy_images(dataframe, folder_name):

    count = 0
    missing = 0

    for _, row in dataframe.iterrows():

        img_id = row["image_id"]
        label = row["dx"]

        source = find_image(img_id)

        if source is None:
            print("Image missing:", img_id)
            missing += 1
            continue

        destination = os.path.join(
            output_dir,
            folder_name,
            label,
            img_id + ".jpg"
        )

        shutil.copy2(source, destination)

        count += 1

    print("\n", folder_name, "images copied:", count)
    print("Missing images:", missing)

# ================= EXECUTION =================

copy_images(train_df, "train")
copy_images(val_df, "val")
copy_images(test_df, "test")

# ================= CHECK SPLIT =================

print("\n========== DATASET SUMMARY ==========")

print("Training images:", len(train_df))
print("Validation images:", len(val_df))
print("Testing images:", len(test_df))

print("\nTraining distribution:")
print(train_df["dx"].value_counts())

print("\nValidation distribution:")
print(val_df["dx"].value_counts())

print("\nTesting distribution:")
print(test_df["dx"].value_counts())

# Check lesion overlap
train_groups = set(train_df["group_id"])
val_groups = set(val_df["group_id"])
test_groups = set(test_df["group_id"])

print("\n========== LEAKAGE CHECK ==========")

print("Train-Val overlap:", len(train_groups & val_groups))
print("Train-Test overlap:", len(train_groups & test_groups))
print("Val-Test overlap:", len(val_groups & test_groups))

print("\nDataset organization completed!")
