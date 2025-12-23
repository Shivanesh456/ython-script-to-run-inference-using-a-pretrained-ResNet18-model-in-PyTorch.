from torchvision.datasets import ImageNet

print("Building ImageNet meta cache...")

dataset = ImageNet(
    root="data/imagenet_root",
    split="val"
)

print("✅ meta.bin created successfully")
print("Number of images:", len(dataset))
