from datasets import load_dataset
from pathlib import Path

OUTPUT_DIR = Path("dataset/positive_source/mango_pest_raw")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Mengunduh dataset raw Mango Pest...")
dataset = load_dataset(
    "Project-AgML/mango_pest_original_classification",
    name="raw",
    split="train"
)

print(f"Total gambar ditemukan: {len(dataset)}")

for i, item in enumerate(dataset):
    image = item["image"].convert("RGB")
    label = dataset.features["label"].int2str(item["label"])

    filename = f"mango_{i:04d}_{label}.jpg"
    image.save(OUTPUT_DIR / filename, quality=95)

    if (i + 1) % 50 == 0:
        print(f"Tersimpan: {i + 1}/{len(dataset)}")

print("\nSelesai!")
print(f"Lokasi: {OUTPUT_DIR}")
print(f"Jumlah gambar: {len(list(OUTPUT_DIR.glob('*.jpg')))}")
