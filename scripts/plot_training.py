
import pandas as pd
import matplotlib.pyplot as plt

# Membaca riwayat training model 9 kelas
cnn = pd.read_csv("results/cnn_9class_history.csv")
mobilenet = pd.read_csv("results/mobilenet_9class_history.csv")

# Grafik perbandingan accuracy
plt.figure(figsize=(10, 5))

plt.plot(cnn["epoch"] + 1, cnn["accuracy"], label="CNN Train")
plt.plot(cnn["epoch"] + 1, cnn["val_accuracy"], label="CNN Validation")

plt.plot(mobilenet["epoch"] + 1, mobilenet["accuracy"], label="MobileNetV2 Train")
plt.plot(mobilenet["epoch"] + 1, mobilenet["val_accuracy"], label="MobileNetV2 Validation")

plt.title("Perbandingan Accuracy CNN dan MobileNetV2 (9 Kelas)")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.xticks(range(1, 11))
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("results/comparison_accuracy_9class.png", dpi=300)
plt.close()

# Grafik perbandingan loss
plt.figure(figsize=(10, 5))

plt.plot(cnn["epoch"] + 1, cnn["loss"], label="CNN Train")
plt.plot(cnn["epoch"] + 1, cnn["val_loss"], label="CNN Validation")

plt.plot(mobilenet["epoch"] + 1, mobilenet["loss"], label="MobileNetV2 Train")
plt.plot(mobilenet["epoch"] + 1, mobilenet["val_loss"], label="MobileNetV2 Validation")

plt.title("Perbandingan Loss CNN dan MobileNetV2 (9 Kelas)")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.xticks(range(1, 11))
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("results/comparison_loss_9class.png", dpi=300)
plt.close()

print("Grafik training 9 kelas berhasil disimpan!")
print("results/comparison_accuracy_9class.png")
print("results/comparison_loss_9class.png")

