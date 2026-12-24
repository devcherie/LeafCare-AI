from pathlib import Path
from PIL import Image
import random
import shutil

random.seed(42)

SOURCE_DIRS = [
    Path("dataset/negative_source/plant_leaves_400"),
    Path("dataset/negative_source/non_leaf_objects_400")
]

OUTPUT_DIR = Path("dataset/split_9class")
CLASS_NAME = "Not_Mango_Leaf"

images = []

for source in SOURCE_DIRS:
    images.extend(source.glob("*.jpg"))

if len(images) != 800:
    raise ValueError(f"Seharusnya 800 gambar, ditemukan {len(images)}")

random.shuffle(images)

splits = {
    "train": images[:560],
    "val": images[560:680],
    "test": images[680:800]
}

for split_name, files in splits.items():
    destination = OUTPUT_DIR / split_name / CLASS_NAME
    destination.mkdir(parents=True, exist_ok=True)

    for index, source in enumerate(files, start=1):
        with Image.open(source) as image:
            image.convert("RGB").save(
                destination / f"negative_{index:04d}.jpg",
                format="JPEG",
                quality=90,
                optimize=True
            )

    print(f"{split_name}: {len(files)} gambar")

print("\nPembagian kelas Not_Mango_Leaf selesai!")
