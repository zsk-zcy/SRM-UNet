# SRM-UNet

PyTorch implementation of **SRM-UNet: A Lightweight Structure-Region Guided Network with Multi-Receptive-Field Learning for Dermoscopic Skin Lesion Segmentation**.

SRM-UNet is a lightweight U-shaped network for dermoscopic skin lesion segmentation. It contains a Structure-aware Local-Global Encoder (SLGE) and a Prior-guided Refinement after Fusion (PRSF) module to improve lesion-region consistency and boundary recovery.

## Requirements

```bash
pip install -r requirements.txt
```

A minimal environment includes:

```text
torch
torchvision
numpy
Pillow
matplotlib
```

Please install the PyTorch version that matches your CUDA environment.

## Repository Structure

```text
SRM-UNet/
├── train.py
├── Predict.py
├── DataLoading.py
├── SkinDataAugmentor.py
├── loss.py
├── models/
│   └── SRM_Unet.py
├── metric/
│   └── segmentation_metrics.py
├── utils/
│   └── utils.py
└── README.md
```

## Dataset Format

Please organize images and masks as paired folders:

```text
dataset/
├── imgs/
│   ├── train/
│   ├── val/
│   └── test/
└── mask/
    ├── train/
    ├── val/
    └── test/
```

If no official split is provided, the code can randomly split the dataset according to `val_split` and `test_split`.

## Training

Modify the dataset paths and training settings in `train.py`:

```python
CONFIG = {
    "image_path": "path/to/images",
    "mask_path": "path/to/masks",
    "img_size": 256,
    "num_classes": 1,
    "features": [16, 24, 32, 40, 48],
    "batch_size": 8,
    "num_epochs": 300,
}
```

Then run:

```bash
python train.py
```

The best model will be saved in:

```text
results/<run_name>/checkpoint/
```

## Testing

Modify the test configuration in `Predict.py`, especially:

```python
"image_path": "path/to/images",
"mask_path": "path/to/masks",
"predict_checkpoint_path": "path/to/best_model.pth",
```

Then run:

```bash
python Predict.py
```

The script reports Dice, mIoU, Accuracy, Sensitivity, and Specificity, and saves prediction results under the `results/` directory.

## Citation

If you find this work useful, please cite:

```bibtex
@article{zhang2026srmunet,
  title={SRM-UNet: A Lightweight Structure-Region Guided Network with Multi-Receptive-Field Learning for Dermoscopic Skin Lesion Segmentation},
  author={Zhang, Shikai and Zhu, Kaiyan and Mao, Yuhang and Dai, Yuanbo and Zhao, Wenru},
  journal={},
  year={2026}
}
```

## Contact

For questions, please contact the corresponding author or open an issue.
