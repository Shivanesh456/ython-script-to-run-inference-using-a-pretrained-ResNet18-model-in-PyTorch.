# ResNet-18 ImageNet Inference (PyTorch)

This project demonstrates end-to-end inference using a pretrained ResNet-18 model on the ImageNet-2012 validation dataset with PyTorch. The implementation evaluates Top-1 and Top-5 accuracy and matches the official ResNet-18 benchmark results.

--------------------------------------------------

PROJECT OVERVIEW

- Uses pretrained ResNet-18 from torchvision
- Runs inference on all 50,000 ImageNet validation images
- Computes Top-1 and Top-5 accuracy
- Uses torchvision-compatible ImageNet dataset structure
- Results match official published benchmarks

--------------------------------------------------

REPOSITORY STRUCTURE

resnet18_inference/
│
├── inference.py
├── prepare_imagenet_val.py
├── build_imagenet_meta.py
├── requirements.txt
└── README.md

--------------------------------------------------

SETUP

1. Create virtual environment (recommended)

python -m venv venv
venv\\Scripts\\activate

2. Install dependencies

pip install -r requirements.txt

requirements.txt contents:

torch
torchvision
tqdm
pillow
numpy

--------------------------------------------------

IMAGENET DATASET SETUP

ImageNet data is NOT included due to licensing restrictions.

Required files:
- ILSVRC2012_val.tar
- ILSVRC2012_devkit_t12.tar.gz
- ILSVRC2012_validation_ground_truth.txt

Expected directory structure after setup:

data/
└── imagenet_root/
    ├── val/
    │   ├── n01440764/
    │   ├── n02088094/
    │   └── ...
    ├── ILSVRC2012_devkit_t12/
    │   ├── meta.bin
    │   └── ...
    └── ILSVRC2012_devkit_t12.tar.gz

--------------------------------------------------

DATASET PREPARATION

Step 1: Build ImageNet metadata cache

python build_imagenet_meta.py

Step 2: Organize validation images into WNID folders

python prepare_imagenet_val.py

This step converts the raw ImageNet validation images into a torchvision-compatible WNID folder structure.

--------------------------------------------------

RUNNING INFERENCE

python inference.py

- Device: CPU
- Dataset size: 50,000 images
- Progress is displayed during execution

--------------------------------------------------

RESULTS

Final results obtained:

Top-1 Accuracy: 69.76%
Top-5 Accuracy: 89.08%

--------------------------------------------------

BENCHMARK COMPARISON

Official ResNet-18:
- Top-1 Accuracy: ~69.8%
- Top-5 Accuracy: ~89.1%

This implementation:
- Top-1 Accuracy: 69.76%
- Top-5 Accuracy: 89.08%

Results are consistent with the official ResNet-18 benchmarks.

--------------------------------------------------

KEY LEARNINGS

- ImageNet labels are based on WNIDs, not class names
- Torchvision requires correct dataset structure and metadata
- Incorrect folder structure leads to near-zero accuracy
- Dataset preparation is critical for correct evaluation

--------------------------------------------------

NOT INCLUDED

- ImageNet images
- ImageNet devkit files
- Large dataset archives

--------------------------------------------------

CONCLUSION

This project provides a correct, reproducible implementation of ResNet-18 inference on ImageNet using PyTorch, achieving benchmark-level accuracy and demonstrating real-world dataset preparation challenges.
