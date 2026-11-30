
# Microscopy Instance Segmentation

**Computer Vision | Deep Learning | Cellpose-SAM | Transfer Learning**

An end-to-end deep learning pipeline for automated instance segmentation of flax fibre cross-sections in microscopy images.

Developed during a research internship at the Georges Friedel Laboratory (LGF), Mines Saint-Étienne, France.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![Cellpose](https://img.shields.io/badge/Cellpose--SAM-4.2.1.1-blue)
![CVAT](https://img.shields.io/badge/Annotation-CVAT-orange)
![HPC](https://img.shields.io/badge/Computing-HPC-76B900)

## Segmentation Results

<table>
  <tr>
    <th>Preprocessed Microscopy Image</th>
    <th>Predicted Instance Segmentation</th>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/original.png" width="100%" alt="Preprocessed flax fibre microscopy image">
    </td>
    <td align="center" width="50%">
      <img src="assets/segmentation.png" width="100%" alt="Cellpose-SAM instance segmentation">
    </td>
  </tr>
</table>

*Example of flax fibre instance segmentation using the fine-tuned Cellpose-SAM model. Each coloured region represents a predicted individual fibre instance.*

## Project Overview

Accurate identification and segmentation of individual flax fibres is important for quantitative microstructure analysis in materials science.

Manual segmentation of high-resolution microscopy images is particularly challenging due to irregular fibre shapes, densely packed instances, touching boundaries and variations in image contrast.

This project develops an automated segmentation workflow combining image processing, deep learning, model-assisted annotation and iterative model fine-tuning.

## Key Features

- Automated fusion of paired microscopy images.
- Image contrast enhancement and preprocessing using OpenCV.
- Instance segmentation with a fine-tuned Cellpose-SAM model.
- Half-scale image and mask processing.
- Batch inference and segmentation visualisation.
- Automatic generation of COCO annotations for CVAT.
- Human-in-the-loop annotation and correction.
- Conversion of CVAT annotations into instance-labelled training masks.
- CPU/GPU execution and optional HPC training.
- Configurable training and inference parameters.

## Technical Workflow

```mermaid
flowchart TD
    A[Paired Microscopy Images] --> B[Image Fusion]
    B --> C[Contrast Enhancement]
    C --> D[Cellpose-SAM Prediction]
    D --> E[COCO Annotation Export]
    D --> F[Segmentation Visualisation]
    E --> G[CVAT Manual Correction]
    G --> H[Instance Mask Conversion]
    H --> I[Image and Mask Rescaling]
    I --> J[Cellpose-SAM Fine-Tuning]
    J --> K[Model Evaluation]
    K --> L[Updated Segmentation Model]
    L --> D
```

The workflow enables iterative improvement of segmentation quality through model-assisted annotation and human correction.

## Methodology

### 1. Image Preprocessing

- Fusion of paired microscopy images.
- Contrast enhancement to improve fibre boundary visibility.
- Preparation of consistent images for training and prediction.
- Half-scale processing of high-resolution images.

### 2. Model-Assisted Annotation

- Initial instance segmentation using Cellpose-SAM.
- Automatic export of predictions in COCO JSON format.
- Import and correction of predicted polygons in CVAT.
- Export of corrected instance segmentation masks.

### 3. Model Fine-Tuning

- Transfer learning using the pretrained Cellpose-SAM model.
- Domain-specific training on annotated flax fibre images.
- Consistent resizing of images and instance masks.
- Separate training and validation images.
- Generation of training reports, loss logs and mask alignment previews.

### 4. Inference and Visualisation

- Batch and single-image inference.
- Configurable segmentation thresholds.
- Generation of colour-coded segmentation overlays.
- Export of predictions for further annotation and correction.

## Training Configuration

| Parameter | Configuration |
|---|---|
| Segmentation model | Cellpose-SAM |
| Base model | cpsam_v2 |
| Cellpose version | 4.2.1.1 |
| Original image resolution | 2448 x 1920 |
| Training resolution | 1224 x 960 |
| Initial training images | 2C, 4C |
| Validation image | 1C |
| Epochs | 100 |
| Samples per epoch | 32 |
| Training tile size | 256 |
| Training strategy | Transfer learning / Fine-tuning |

Training and inference configurations can be customised according to the dataset and available computing resources.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Deep Learning | PyTorch, Cellpose-SAM |
| Computer Vision | OpenCV |
| Numerical Processing | NumPy, SciPy |
| Image Processing | Pillow, tifffile |
| Annotation | CVAT, COCO |
| Computing | GPU, HPC |
| Version Control | Git, GitHub |

## Repository Structure

```text
microscopy-instance-segmentation/
├── all_flax_pictures/
│   ├── Combine_picture_fusion.py
│   └── image_enforce.py
├── CVAT/
│   └── output/
│       └── convert_mask_tif.py
├── predict/
│   ├── predict_cellpose.py
│   └── predict_cellpose_halfscale.py
├── training/
│   ├── train_cellpose.py
│   └── train_cellpose_halfscale.py
├── centaure_hpc/
├── assets/
│   ├── original.png
│   └── segmentation.png
├── .gitignore
├── WORKFLOW.md
└── README.md
```

## Installation

The local workflow uses Python 3.12 and supports Windows 10/11.

Create a virtual environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install torch cellpose==4.2.1.1 opencv-python numpy pillow scipy tifffile
```

A compatible GPU environment is recommended for model training.

## Quick Start

Run the following commands from the repository root after preparing the required images, annotations and model weights.

### Image fusion

```powershell
python all_flax_pictures/Combine_picture_fusion.py
```

### Contrast enhancement

```powershell
python all_flax_pictures/image_enforce.py
```

### Model inference

```powershell
python predict/predict_cellpose_halfscale.py
```

### Annotation mask conversion

```powershell
python CVAT/output/convert_mask_tif.py
```

### Model fine-tuning

```powershell
python training/train_cellpose_halfscale.py
```

### Detailed Documentation

For complete installation instructions, data preparation, CVAT annotation settings, model configuration, training customisation and troubleshooting, see:

**[Complete Workflow and User Guide](WORKFLOW.md)**

## Potential Applications

- Individual fibre identification and counting.
- Cross-sectional area measurement.
- Fibre morphology analysis.
- Quantitative microstructure characterisation.
- Automated microscopy image analysis.

## Data and Model Availability

The complete research dataset and fine-tuned model weights are not included in this repository.

The repository focuses on the segmentation methodology, implementation and workflow documentation.

Additional data preparation and model training are required to reproduce the complete workflow.

## Acknowledgements

This project was developed during a research internship at the Georges Friedel Laboratory (LGF), Mines Saint-Étienne, France.
