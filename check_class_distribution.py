
import os

dataset_path = r"D:\data\processed_dataset_v2"

folders = ["train", "val", "test"]

for folder in folders:
    print("\n", folder.upper(), "DATASET")
    folder_path = os.path.join(dataset_path, folder)

    total = 0

    for class_name in sorted(os.listdir(folder_path)):
        class_path = os.path.join(folder_path, class_name)

        if os.path.isdir(class_path):
            count = len([
                file for file in os.listdir(class_path)
                if file.lower().endswith((".jpg", ".jpeg", ".png"))
            ])

            total += count
            print(class_name, ":", count)

    print("Total images:", total)
