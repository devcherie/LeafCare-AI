
from pathlib import Path
import random
import shutil

# Lokasi dataset asli
SOURCE_DIR = Path("dataset/MLD24/MLD24")

# Lokasi hasil pembagian dataset
OUTPUT_DIR = Path("dataset/split")

# Persentase pembagian data
SPLITS = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15
}

# Agar hasil pengacakan selalu sama
random.seed(42)

# Membaca semua folder kelas
classes = sorted(
    folder for folder in SOURCE_DIR.iterdir()
    if folder.is_dir()
)

for class_dir in classes:
    images = sorted(class_dir.glob("*.jpg"))
    random.shuffle(images)

    total = len(images)
    train_end = int(total * SPLITS["train"])
    val_end = train_end + int(total * SPLITS["val"])

    split_data = {
        "train": images[:train_end],
        "val": images[train_end:val_end],
        "test": images[val_end:]
    }

    for split_name, split_images in split_data.items():
        destination = OUTPUT_DIR / split_name / class_dir.name
        destination.mkdir(parents=True, exist_ok=True)

        for image_path in split_images:
            shutil.copy2(image_path, destination / image_path.name)

        print(f"{class_dir.name} - {split_name}: {len(split_images)} gambar")

print("\nPembagian dataset selesai!")
print("Lokasi hasil:", OUTPUT_DIR)
