from pathlib import Path
import shutil

SOURCE = Path("dataset/detection")
EXTRA = Path("dataset/positive_split")
OUTPUT = Path("dataset/detection_v2")

if OUTPUT.exists():
    shutil.rmtree(OUTPUT)

# Salin dataset deteksi lama agar tetap utuh.
shutil.copytree(SOURCE, OUTPUT)

# Tambahkan foto mangga dari dataset baru ke setiap pembagian.
for split in ["train", "val", "test"]:
    source = EXTRA / split / "Mango_Leaf"
    target = OUTPUT / split / "Mango_Leaf"
    target.mkdir(parents=True, exist_ok=True)

    for file in source.glob("*.jpg"):
        shutil.copy2(file, target / file.name)

# Periksa jumlah akhir.
print("=== DATASET DETECTION V2 ===")

for split in ["train", "val", "test"]:
    print(f"\n{split.upper()}")

    for label in ["Mango_Leaf", "Not_Mango_Leaf"]:
        folder = OUTPUT / split / label
        count = len(list(folder.glob("*")))
        print(f"{label}: {count}")

print("\nDataset detection_v2 berhasil dibuat.")
