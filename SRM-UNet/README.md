# SRM-UNet

PyTorch implementation of **SRM-UNet: A Lightweight Structure-Region Guided Network with Multi-Receptive-Field Learning for Dermoscopic Skin Lesion Segmentation**.

SRM-UNet is a lightweight U-shaped network for dermoscopic skin lesion segmentation. It contains a **Structure-aware Local-Global Encoder (SLGE)** and a **Prior-guided Refinement after Fusion (PRSF)** module. SLGE extracts local-global structural representations and generates structure priors, while PRSF combines decoder-derived region priors with encoder-derived structure priors to improve lesion-region consistency and boundary recovery.

## Requirements

Install the required packages with:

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

Please install the PyTorch version that matches your CUDA environment. The experiments in the paper were conducted with GPU acceleration.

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
│   ├── segmentation_metrics.py
│   └── inference_speed.py
├── utils/
│   └── utils.py
├── requirements.txt
└── README.md
```

## Dataset Download

The datasets used in this study are publicly available and should be downloaded from their official websites. This repository does **not** redistribute the original images or masks due to dataset license restrictions.

Please download the datasets from the following official sources and organize the images and masks according to the folder structure described below. ISIC2017 and ISIC2018 are used for training, validation, and testing. PH2 is used as an external test set.

| Dataset | Official website |
|---|---|
| ISIC2017 | https://challenge.isic-archive.com/landing/2017/ |
| ISIC2018 | https://challenge.isic-archive.com/landing/2018/ |
| ISIC challenge data downloads | https://challenge.isic-archive.com/data/ |
| PH2 | https://www.fc.up.pt/addi/ph2%20database.html |

Please follow the license, citation, and terms-of-use requirements of each dataset when using them for research.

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

The image and mask filenames should correspond to each other. To reproduce the paper results, please use the same dataset organization and split setting as described in the manuscript. If no official split is provided, the code can randomly split the dataset according to `val_split` and `test_split`.

## Preprocessing and Data Augmentation

All preprocessing and augmentation operations are implemented in `SkinDataAugmentor.py`.

Images and masks are resized to **256 × 256** pixels. Image resizing uses bilinear interpolation, whereas mask resizing uses nearest-neighbor interpolation to preserve label values.

During training, paired image-mask augmentation is applied to maintain spatial consistency between images and masks. The training augmentation includes:

- random horizontal flipping;
- random vertical flipping;
- random rotation with angles selected from `[-30°, -15°, 15°, 30°]`.

During validation and testing, only resizing, tensor conversion, and normalization are performed. The segmentation masks are converted into binary masks for the binary lesion segmentation task.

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

## Ablation Settings

Ablation experiments can be reproduced by modifying the corresponding switches in `train.py`.

| Variant | Example setting |
|---|---|
| w/o SLGE | `use_slge=False` |
| w/o PRSF | `use_prsf=False` |
| w/o Region Prior | `prsf_use_region_prior=False` |
| w/o Structure Prior | `prsf_use_structure_prior=False` |
| w/o Auxiliary Region Supervision | `prsf_enable_aux_mask_supervision=False` |
| w/o Prior Modulation | `prsf_disable_prior_modulation=True` |
| w/o MD-DSConv | `prsf_use_multidilated_dsconv=False` |

When reporting validation or test performance, auxiliary region supervision and boundary supervision are used only during training. The final segmentation output is used for evaluation.

## Model Complexity and Inference Speed

The number of parameters and FLOPs can be used to evaluate model complexity. Inference speed can be measured using the same forward-only protocol as described in the paper.

Example command:

```bash
python metric/inference_speed.py --model all --warmup 50 --repeats 300 --rounds 5
```

The inference speed benchmark uses the test-time forward mode of each model. The timed region excludes model construction, data loading, host-to-device transfer, post-processing, metric computation, and file I/O.

## Reproducing Paper Results

| Paper result | Script / setting |
|---|---|
| Main training | `python train.py` |
| Testing | `python Predict.py` |
| Segmentation metrics | `metric/segmentation_metrics.py` |
| Data augmentation | `SkinDataAugmentor.py` |
| Ablation study | Modify ablation switches in `train.py` |
| Inference speed | `python metric/inference_speed.py --model all` |

Please make sure that the dataset paths, image size, channel configuration, training epochs, and evaluation settings are consistent with those reported in the manuscript.

## Checkpoints and Logs

Training outputs are saved under the `results/` directory. A typical output structure is:

```text
results/<run_name>/
├── checkpoint/
├── logs/
├── predictions/
└── metrics.csv
```

The exact contents may depend on the training and testing configuration.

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

## License

This project is released under the MIT License. Please see `LICENSE` for details.

## Contact

For questions, please contact the corresponding author or open an issue.
