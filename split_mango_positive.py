from pathlib import Path
from sklearn.model_selection import train_test_split
import shutil

SOURCE = Path("dataset/positive_source/mango_pest_raw")
OUTPUT = Path("dataset/positive_split")

files = sorted(SOURCE.glob("*.jpg"))

# Label asli digunakan untuk menjaga proporsi kelas saat pembagian.
labels = [f.stem.split("_", 2)[2] for f in files]

train_files, temp_files, train_labels, temp_labels = train_test_split(
    files,
    labels,
    test_size=0.30,
    random_state=42,
    stratify=labels
)

val_files, test_files = train_test_split(
    temp_files,
    test_size=77 / 153,
    random_state=42,
    stratify=temp_labels
)

splits = {
    "train": train_files,
    "val": val_files,
    "test": test_files
}

if OUTPUT.exists():
    shutil.rmtree(OUTPUT)

for split, split_files in splits.items():
    target = OUTPUT / split / "Mango_Leaf"
    target.mkdir(parents=True, exist_ok=True)

    for file in split_files:
        shutil.copy2(file, target / file.name)

    print(f"{split}: {len(split_files)} gambar")

print("\nPembagian data tambahan selesai.")
