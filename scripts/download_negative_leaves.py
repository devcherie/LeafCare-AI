from datasets import load_dataset
from collections import defaultdict
from pathlib import Path
import random

random.seed(42)

OUTPUT_DIR = Path("dataset/negative_source/plant_leaves_400")

if OUTPUT_DIR.exists():
    raise FileExistsError(f"Folder {OUTPUT_DIR} sudah ada.")

print("Mengakses dataset Plant Doc...", flush=True)

ds = load_dataset(
    "Project-AgML/plant_doc_classification",
    split="train",
    streaming=True
)

names = ds.features["label"].names
rare_class = "Tomato two spotted spider mites leaf"

eligible = [
    i for i, name in enumerate(names)
    if name != rare_class
]

samples = defaultdict(list)

print("Mengambil sampel gambar...", flush=True)

shuffled = ds.shuffle(seed=42, buffer_size=500)

for item in shuffled:
    label = item["label"]

    if label in eligible and len(samples[label]) < 15:
        samples[label].append(item["image"])

    if all(len(samples[i]) == 15 for i in eligible):
        break

selected = []

for label in eligible:
    selected.extend(
        (names[label], image)
        for image in samples[label]
    )

if len(selected) < 400:
    raise RuntimeError(f"Sampel hanya terkumpul {len(selected)} gambar.")

random.shuffle(selected)
selected = selected[:400]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for index, (label, image) in enumerate(selected, start=1):
    image.convert("RGB").save(
        OUTPUT_DIR / f"leaf_{index:04d}.jpg",
        format="JPEG",
        quality=90,
        optimize=True
    )

print("\nPengambilan selesai!")
print("Total gambar:", len(selected))
print("Jumlah kelas:", len(set(label for label, _ in selected)))
print("Lokasi:", OUTPUT_DIR)
