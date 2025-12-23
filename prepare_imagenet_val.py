import os
import shutil
from torchvision.datasets.imagenet import load_meta_file

BASE = r"D:\resnet18_inference\data\imagenet_root"
VAL_DIR = os.path.join(BASE, "val")
DEVKIT_DIR = os.path.join(BASE, "ILSVRC2012_devkit_t12")

print("Loading ImageNet metadata...")

# wnid_to_classes is an OrderedDict-like mapping
wnid_to_classes, _ = load_meta_file(DEVKIT_DIR)

# Build index -> wnid mapping (ORDER MATTERS)
idx_to_wnid = list(wnid_to_classes.keys())

# Load validation labels (1-based → 0-based)
labels_file = os.path.join(BASE, "ILSVRC2012_validation_ground_truth.txt")
with open(labels_file) as f:
    labels = [int(x.strip()) - 1 for x in f]

# Collect validation images
images = sorted([f for f in os.listdir(VAL_DIR) if f.endswith(".JPEG")])

print(f"Images: {len(images)}")
print(f"Labels: {len(labels)}")

assert len(images) == len(labels) == 50000

# Create WNID folders
for wnid in idx_to_wnid:
    os.makedirs(os.path.join(VAL_DIR, wnid), exist_ok=True)

# Move images
for i, (img, label) in enumerate(zip(images, labels), 1):
    wnid = idx_to_wnid[label]
    shutil.move(
        os.path.join(VAL_DIR, img),
        os.path.join(VAL_DIR, wnid, img)
    )

    if i % 5000 == 0:
        print(f"Processed {i}/50000")

print("✅ ImageNet validation set organized into WNID folders (torchvision-compatible)")
