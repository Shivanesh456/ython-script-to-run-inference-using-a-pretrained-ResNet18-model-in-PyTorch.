import torch
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
from tqdm import tqdm

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # Load pretrained ResNet18
    model = models.resnet18(pretrained=True)
    model.eval()
    model.to(device)

    # ImageNet preprocessing
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    # ImageNet root (THIS MATCHES YOUR FOLDER)
    imagenet_root = "data/imagenet_root"

    # Load validation dataset (labels handled internally)
    dataset = datasets.ImageNet(
        root=imagenet_root,
        split="val",
        transform=transform
    )

    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0
    )

    top1 = 0
    top5 = 0
    total = 0

    print("Running ImageNet inference...")

    with torch.no_grad():
        for images, labels in tqdm(loader):
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            # Top-1
            preds1 = outputs.argmax(1)
            top1 += (preds1 == labels).sum().item()

            # Top-5
            preds5 = outputs.topk(5, 1, True, True)[1]
            top5 += preds5.eq(labels.view(-1, 1)).sum().item()

            total += labels.size(0)

    print("\n===== Final Results =====")
    print(f"Top-1 Accuracy: {100 * top1 / total:.2f}%")
    print(f"Top-5 Accuracy: {100 * top5 / total:.2f}%")

if __name__ == "__main__":
    main()
