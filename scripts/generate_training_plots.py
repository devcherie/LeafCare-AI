import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

OUTPUT_DIR = Path("results/training_plots")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

stages = {
    "detection": {
        "title": "Stage 1 - Mango Leaf Detection",
        "cnn": "results/detection_cnn_v2_history.csv",
        "mobilenet": "results/detection_mobilenet_v2_history.csv",
    },
    "classification": {
        "title": "Stage 2 - Mango Leaf Disease Classification",
        "cnn": "results/legacy_8class/cnn_history.csv",
        "mobilenet": "results/legacy_8class/mobilenet_history.csv",
    },
}

for stage_name, config in stages.items():
    cnn = pd.read_csv(config["cnn"])
    mobilenet = pd.read_csv(config["mobilenet"])

    # Grafik accuracy
    plt.figure(figsize=(10, 6))
    plt.plot(cnn["epoch"] + 1, cnn["accuracy"], label="CNN Train")
    plt.plot(cnn["epoch"] + 1, cnn["val_accuracy"], label="CNN Validation")
    plt.plot(mobilenet["epoch"] + 1, mobilenet["accuracy"], label="MobileNetV2 Train")
    plt.plot(mobilenet["epoch"] + 1, mobilenet["val_accuracy"], label="MobileNetV2 Validation")

    plt.title(f'{config["title"]}\nAccuracy')
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1.05)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"{stage_name}_accuracy.png", dpi=300)
    plt.close()

    # Grafik loss
    plt.figure(figsize=(10, 6))
    plt.plot(cnn["epoch"] + 1, cnn["loss"], label="CNN Train")
    plt.plot(cnn["epoch"] + 1, cnn["val_loss"], label="CNN Validation")
    plt.plot(mobilenet["epoch"] + 1, mobilenet["loss"], label="MobileNetV2 Train")
    plt.plot(mobilenet["epoch"] + 1, mobilenet["val_loss"], label="MobileNetV2 Validation")

    plt.title(f'{config["title"]}\nLoss')
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"{stage_name}_loss.png", dpi=300)
    plt.close()

    print(f"Grafik {stage_name} berhasil dibuat.")

print("\nSemua grafik training selesai dibuat.")
print(f"Lokasi: {OUTPUT_DIR}")
