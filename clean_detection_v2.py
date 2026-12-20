from pathlib import Path
from collections import defaultdict
import hashlib
import shutil

SOURCE = Path("dataset/detection_v2")
OUTPUT = Path("dataset/detection_v2_clean")

splits = ["train", "val", "test"]
classes = ["Mango_Leaf", "Not_Mango_Leaf"]

# Periksa apakah gambar identik memiliki label berbeda.
hash_labels = defaultdict(set)

for split in splits:
    for cls in classes:
        for file in (SOURCE / split / cls).glob("*"):
            if file.is_file():
                digest = hashlib.md5(file.read_bytes()).hexdigest()
                hash_labels[digest].add(cls)

conflicts = {
    digest: labels
    for digest, labels in hash_labels.items()
    if len(labels) > 1
}

if conflicts:
    print("Ditemukan gambar identik dengan label berbeda!")
    print("Pembersihan dibatalkan. Perlu pemeriksaan manual.")
    raise SystemExit

if OUTPUT.exists():
    shutil.rmtree(OUTPUT)

OUTPUT.mkdir(parents=True)

seen = set()
removed = 0

for split in splits:
    for cls in classes:
        source_folder = SOURCE / split / cls
        target_folder = OUTPUT / split / cls
        target_folder.mkdir(parents=True, exist_ok=True)

        for file in sorted(source_folder.glob("*")):
            if not file.is_file():
                continue

            digest = hashlib.md5(file.read_bytes()).hexdigest()

            if digest in seen:
                removed += 1
                continue

            seen.add(digest)
            shutil.copy2(file, target_folder / file.name)

print("=== PEMBERSIHAN SELESAI ===")

for split in splits:
    print(f"\n{split.upper()}")

    for cls in classes:
        count = len(list((OUTPUT / split / cls).glob("*")))
        print(f"{cls}: {count}")

print("\nTotal gambar duplikat dibuang:", removed)
print("Dataset bersih:", OUTPUT)
