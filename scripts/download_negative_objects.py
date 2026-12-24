import tensorflow_datasets as tfds
from pathlib import Path
from PIL import Image
import numpy as np

OUTPUT_DIR = Path("dataset/negative_source/non_leaf_objects_400")

if OUTPUT_DIR.exists():
    raise FileExistsError(f"Folder {OUTPUT_DIR} sudah ada.")

class_names = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

print("Mengakses CIFAR-10...", flush=True)

dataset = tfds.load(
    "cifar10",
    split="train",
    as_supervised=True,
    shuffle_files=False
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

counts = {name: 0 for name in class_names}

for image, label in tfds.as_numpy(dataset):
    label = int(label)
    class_name = class_names[label]

    if counts[class_name] >= 40:
        continue

    image = Image.fromarray(image).resize((224, 224))
    image.save(
        OUTPUT_DIR / f"{class_name}_{counts[class_name]+1:03d}.jpg",
        format="JPEG",
        quality=90
    )

    counts[class_name] += 1

    if all(counts[name] == 40 for name in class_names):
        break

print("\nPengambilan selesai!")
print("Total gambar:", sum(counts.values()))
for name, total in counts.items():
    print(f"{name}: {total}")
print("Lokasi:", OUTPUT_DIR)
