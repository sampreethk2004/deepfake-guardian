# Advanced Deepfake Detection# Advanced Deepfake Detection (PBL)



> **A complete end-to-end system for detecting deepfake media using deep learning with PyTorch and Streamlit**This repository contains a starter scaffold for an advanced deepfake detection project. It includes dataset utilities, training/evaluation scripts using PyTorch, and a Streamlit demo for quick testing.



---Folders:

- src/: Python source modules

## Table of Contents- data/: dataset helpers and example structure

1. [Overview](#overview)

2. [Features](#features)Quick start (Windows PowerShell):

3. [Project Structure](#project-structure)

4. [Technical Stack](#technical-stack)1. Create & activate a virtual environment (recommended):

5. [Installation & Setup](#installation--setup)

6. [Dataset Preparation](#dataset-preparation)```powershell

7. [Training](#training)python -m venv .venv; .\.venv\Scripts\Activate.ps1

8. [Evaluation](#evaluation)```

9. [Running the Web Application](#running-the-web-application)

10. [Configuration](#configuration)2. Install dependencies:

11. [How It Works](#how-it-works)

12. [Limitations & Future Work](#limitations--future-work)```powershell

13. [References](#references)pip install -r requirements.txt

```

---

3. Prepare your dataset as `data/train/real`, `data/train/fake`, `data/val/real`, `data/val/fake` (ImageFolder-like). Use actual deepfake footage (e.g., FaceForensics++, Celeb-DF) and pre-process frames/crops before training.

## Overview

4. (Optional) Generate a tiny dummy dataset for local smoke tests:

This project implements a **deepfake detection system** that classifies faces in images and videos as **real** or **fake**. It leverages:

```powershell

- **Transfer learning** with ResNet18 (pretrained on ImageNet)"C:/advanced deepfake detection/.venv/Scripts/python.exe" - <<'PY'

- **Configurable classifier head** with dropout and optional hidden layersfrom pathlib import Path

- **Advanced data augmentation** to improve generalizationimport numpy as np

- **Streamlit web interface** for easy image/video upload and inferencefrom PIL import Image

- **Video analysis** via frame sampling and aggregated predictions

root = Path('data')

The system is designed for educational purposes, research, and PBL (Problem-Based Learning) projects. It provides a complete workflow from data preprocessing to model deployment.for split in ['train', 'val']:

	for label in ['real', 'fake']:

---		(root / split / label).mkdir(parents=True, exist_ok=True)

		for idx in range(4):

## Features			arr = np.random.randint(0, 255, (224, 224, 3), dtype='uint8')

			Image.fromarray(arr).save(root / split / label / f'sample_{idx}.jpg')

✅ **Image & Video Support** – Upload images or videos for deepfake detection  print('dummy dataset created')

✅ **Transfer Learning** – Uses pretrained ResNet18 with custom classification head  PY

✅ **Configurable Architecture** – Optional hidden layers, dropout, backbone freezing  ```

✅ **Data Augmentation** – Random crops, flips, color jitter, Gaussian blur, random erasing  

✅ **Training Pipeline** – AdamW optimizer, StepLR scheduler, early stopping  5. Train a model (example):

✅ **Evaluation Metrics** – Accuracy, confusion matrix, extensible to AUROC/F1  

✅ **Interactive UI** – Streamlit app with confidence scores and frame visualization  ```powershell

✅ **Environment Configuration** – `.env` support for paths and hyperparameters  python -m src.train --data_dir data --epochs 15 --batch_size 32 --lr 5e-5 --dropout 0.4 --hidden_dim 256 --step_size 4 --gamma 0.2

```

---

6. Evaluate the checkpoint:

## Project Structure

```powershell

```"C:/advanced deepfake detection/.venv/Scripts/python.exe" - <<'PY'

advanced deepfake detection/from src.eval import evaluate

├── app.py                          # Streamlit web applicationacc, cm = evaluate('models/deepfake_resnet18.pth', 'data')

├── requirements.txt                # Python dependenciesprint('Accuracy:', acc)

├── .env.example                    # Example environment variablesprint('Confusion matrix:\n', cm)

├── README.md                       # This filePY

├── src/```

│   ├── models/

│   │   └── model.py               # DeepfakeClassifier definition, load/save helpers7. Run demo:

│   ├── train.py                   # Training script with augmentation & early stopping

│   ├── eval.py                    # Evaluation script (accuracy, confusion matrix)```powershell

│   ├── utils/streamlit run app.py

│   │   └── utils.py               # Preprocessing transforms (resize, normalize)```

│   └── data/

│       └── preprocessing.py       # Placeholder for advanced preprocessingNotes:

├── data/- This scaffold focuses on structure and reproducibility for a PBL. You should adapt preprocessing and model architecture to your dataset and requirements.

│   ├── train/- The dummy data generator is only for smoke testing; replace with a curated deepfake dataset (e.g., FaceForensics++ or Celeb-DF).

│   │   ├── real/                  # Real face images for training- The Streamlit app will load `models/deepfake_resnet18.pth` and returns “real”/“fake” predictions for uploaded images using the same normalization as training. Customize inference by setting optional env vars such as `MODEL_PATH`, `MODEL_DROPOUT`, `MODEL_HIDDEN_DIM`, or `MODEL_FREEZE_BACKBONE` before launching Streamlit.

│   │   └── fake/                  # Fake face images for training
│   └── val/
│       ├── real/                  # Real face images for validation
│       └── fake/                  # Fake face images for validation
├── models/
│   └── deepfake_resnet18.pth      # Trained model checkpoint
├── logs/                           # Training logs (optional)
├── notebooks/                      # Jupyter notebooks for experimentation
├── scripts/
│   └── download_dataset.py        # Placeholder dataset downloader
├── docs/
│   └── project_overview.md        # Detailed project documentation
└── DeepFake-Detection-master/     # Reference research code
```

---

## Technical Stack

### Core Libraries
| Library | Purpose |
|---------|---------|
| **PyTorch** | Deep learning framework for model training and inference |
| **torchvision** | Pretrained models (ResNet18), image transforms |
| **OpenCV (cv2)** | Video decoding and frame extraction |
| **Pillow (PIL)** | Image loading and manipulation |
| **Streamlit** | Interactive web interface for predictions |
| **scikit-learn** | Evaluation metrics (accuracy, confusion matrix) |
| **NumPy** | Numerical operations and array handling |
| **pandas** | Data organization (optional for logs) |
| **python-dotenv** | Environment variable management |
| **tqdm** | Progress bars during training |

---

## Installation & Setup

### Prerequisites
- **Python 3.8+**
- **Windows PowerShell** (or bash on Linux/macOS)
- **CUDA-compatible GPU** (optional, for faster training)

### Step 1: Clone the Repository
```powershell
cd "C:\"
# Project should be in: C:\advanced deepfake detection
```

### Step 2: Create Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies
```powershell
pip install -r requirements.txt
```

### Step 4: Configure Environment (Optional)
```powershell
cp .env.example .env
# Edit .env to customize MODEL_PATH, DROPOUT, etc.
```

---

## Dataset Preparation

### Required Format
The project expects an **ImageFolder** structure:
```
data/
├── train/
│   ├── real/       # Real face images
│   └── fake/       # Deepfake face images
└── val/
    ├── real/       # Validation real images
    └── fake/       # Validation fake images
```

### Recommended Datasets
- **FaceForensics++** – https://github.com/ondyari/FaceForensics
- **Celeb-DF** – https://github.com/yuezunli/celeb-deepfakeforensics
- **DFDC (Deepfake Detection Challenge)** – https://ai.facebook.com/datasets/dfdc/

### Preprocessing Steps
1. **Extract videos** into individual frames using `ffmpeg` or OpenCV
2. **Detect and crop faces** using MTCNN, RetinaFace, or dlib
3. **Resize to 224×224** (handled automatically by training pipeline)
4. **Balance classes** to avoid bias toward real/fake

### Generate Dummy Dataset (Testing Only)
For quick smoke tests without downloading datasets:
```powershell
.\.venv\Scripts\python.exe - <<'PY'
from pathlib import Path
import numpy as np
from PIL import Image

root = Path('data')
for split in ['train', 'val']:
    for label in ['real', 'fake']:
        (root / split / label).mkdir(parents=True, exist_ok=True)
        for idx in range(4):
            arr = np.random.randint(0, 255, (224, 224, 3), dtype='uint8')
            Image.fromarray(arr).save(root / split / label / f'sample_{idx}.jpg')
print('✓ Dummy dataset created')
PY
```

**⚠️ Warning:** Dummy data will not produce meaningful predictions. Use real datasets for actual training.

---

## Training

### Basic Training Command
```powershell
.\.venv\Scripts\python.exe -m src.train --data_dir data --epochs 15 --batch_size 32
```

### Advanced Training with Hyperparameters
```powershell
.\.venv\Scripts\python.exe -m src.train `
    --data_dir data `
    --epochs 20 `
    --batch_size 32 `
    --lr 5e-5 `
    --weight_decay 1e-4 `
    --dropout 0.4 `
    --hidden_dim 256 `
    --step_size 4 `
    --gamma 0.2 `
    --patience 5 `
    --min_delta 0.005 `
    --output_path models/deepfake_resnet18.pth
```

### Training Arguments Explained
| Argument | Description | Default |
|----------|-------------|---------|
| `--data_dir` | Root directory with train/val folders | `data` |
| `--epochs` | Number of training epochs | `10` |
| `--batch_size` | Batch size for training | `32` |
| `--lr` | Learning rate | `1e-4` |
| `--weight_decay` | L2 regularization | `1e-4` |
| `--dropout` | Dropout probability in classifier head | `0.3` |
| `--hidden_dim` | Hidden layer size (0 to disable) | `512` |
| `--freeze_backbone` | Freeze ResNet backbone weights | `False` |
| `--no_pretrained` | Disable ImageNet pretrained weights | `False` |
| `--step_size` | LR scheduler step size (epochs) | `3` |
| `--gamma` | LR decay factor | `0.5` |
| `--patience` | Early stopping patience | `5` |
| `--min_delta` | Minimum improvement threshold | `0.0` |
| `--output_path` | Path to save best checkpoint | `models/deepfake_resnet18.pth` |

### Training Pipeline Features
- **Data Augmentation:**
  - Random resized crop (80-100% scale)
  - Random horizontal flip
  - Color jitter (brightness, contrast, saturation, hue)
  - Gaussian blur (20% probability)
  - Random erasing (25% probability)
- **Optimizer:** AdamW with weight decay
- **Scheduler:** StepLR (reduces LR every N epochs)
- **Early Stopping:** Stops training if validation accuracy doesn't improve
- **Checkpoint Saving:** Saves best model based on validation accuracy

---

## Evaluation

### Evaluate Trained Model
```powershell
.\.venv\Scripts\python.exe -m src.eval --model_path models/deepfake_resnet18.pth --data_dir data
```

### Example Output
```
Accuracy: 0.8750
Confusion matrix:
 [[45  5]
  [ 3 47]]
```

### Metrics Explained
- **Accuracy:** Overall correct predictions / total predictions
- **Confusion Matrix:**
  ```
  [[TN  FP]
   [FN  TP]]
  ```
  - **TN (True Negative):** Correctly predicted real
  - **FP (False Positive):** Wrongly predicted fake
  - **FN (False Negative):** Wrongly predicted real
  - **TP (True Positive):** Correctly predicted fake

### Adding Custom Metrics
Extend `src/eval.py` to compute:
- **Precision:** TP / (TP + FP)
- **Recall:** TP / (TP + FN)
- **F1-Score:** 2 × (Precision × Recall) / (Precision + Recall)
- **AUROC:** Area under ROC curve

---

## Running the Web Application

### Launch Streamlit App
```powershell
streamlit run app.py
```

### Access the Interface
Open your browser to: **http://localhost:8501**

### Features
1. **Image Upload:**
   - Supports PNG, JPG, JPEG
   - Displays uploaded image
   - Shows prediction (real/fake) with confidence percentage

2. **Video Upload:**
   - Supports MP4, MOV, AVI, MKV
   - Samples frames at configurable intervals
   - Aggregates frame predictions
   - Shows first sampled frame and overall verdict

### Video Prediction Logic
1. Extract frames from uploaded video using OpenCV
2. Sample every Nth frame (default: every 10th frame)
3. Limit to maximum M frames (default: 32 frames)
4. Run each frame through the classifier
5. Average logit scores across all frames
6. Apply softmax to get final probabilities
7. Return class with highest average probability

---

## Configuration

### Environment Variables
Create a `.env` file from `.env.example`:
```bash
MODEL_PATH=models/deepfake_resnet18.pth
MODEL_DROPOUT=0.3
MODEL_HIDDEN_DIM=256
MODEL_FREEZE_BACKBONE=false
VIDEO_MAX_FRAMES=32
VIDEO_SAMPLE_EVERY=10
```

### Variable Descriptions
| Variable | Purpose | Default |
|----------|---------|---------|
| `MODEL_PATH` | Path to trained checkpoint | `models/deepfake_resnet18.pth` |
| `MODEL_DROPOUT` | Dropout rate for inference | `0.3` |
| `MODEL_HIDDEN_DIM` | Hidden layer size (empty to disable) | None |
| `MODEL_FREEZE_BACKBONE` | Whether backbone is frozen | `false` |
| `VIDEO_MAX_FRAMES` | Max frames to sample from video | `32` |
| `VIDEO_SAMPLE_EVERY` | Frame sampling stride | `10` |

---

## How It Works

### 1. Model Architecture
```
Input Image (224×224×3)
        ↓
ResNet18 Backbone (pretrained on ImageNet)
        ↓
Global Average Pooling (512 features)
        ↓
[Optional] Dropout (p=0.3)
        ↓
[Optional] Hidden Layer (512 → 256) + ReLU + BatchNorm + Dropout
        ↓
Final Linear Layer (256/512 → 2)
        ↓
Output Logits [real_score, fake_score]
        ↓
Softmax → Probabilities
        ↓
Prediction: argmax(probabilities)
```

### 2. Preprocessing Pipeline
```python
# Training Transform
transforms.Compose([
    RandomResizedCrop(224, scale=(0.8, 1.0)),
    RandomHorizontalFlip(),
    ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
    RandomApply([GaussianBlur(3)], p=0.2),
    ToTensor(),
    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    RandomErasing(p=0.25, scale=(0.02, 0.15))
])

# Validation/Inference Transform
transforms.Compose([
    Resize(256),
    CenterCrop(224),
    ToTensor(),
    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
```

### 3. Training Loop
1. Load training and validation datasets
2. Initialize model with pretrained ResNet18 weights
3. Set up AdamW optimizer and StepLR scheduler
4. For each epoch:
   - Forward pass on training batch
   - Compute cross-entropy loss
   - Backward pass and optimizer step
   - Evaluate on validation set
   - Check early stopping condition
   - Save checkpoint if validation improves
5. Return best checkpoint

### 4. Video Inference
1. Upload video file via Streamlit
2. Save to temporary location
3. Open video with OpenCV VideoCapture
4. Sample frames at regular intervals
5. Convert BGR → RGB and create PIL images
6. Apply inference transform to each frame
7. Batch process frames through model
8. Average logits across all frames
9. Apply softmax and take argmax
10. Display result with confidence

---

## Limitations & Future Work

### Current Limitations
- ⚠️ **Small Dataset:** Demo checkpoint trained on synthetic dummy data
- ⚠️ **No Face Detection:** Assumes pre-cropped face images
- ⚠️ **Single-Frame Analysis:** Video predictions aggregate frame-level scores without temporal modeling
- ⚠️ **Binary Classification:** Only real vs. fake (no manipulation type detection)
- ⚠️ **Limited Generalization:** May not transfer across different deepfake generation methods

### Planned Improvements
1. **Better Datasets:**
   - Integrate FaceForensics++, Celeb-DF, DFDC
   - Balance real/fake distributions
   - Include multiple manipulation techniques

2. **Advanced Preprocessing:**
   - Automatic face detection and alignment (MTCNN, RetinaFace)
   - Multi-face handling in videos
   - Quality filtering for blurry/occluded faces

3. **Model Enhancements:**
   - Experiment with EfficientNet, Vision Transformers
   - Add temporal modeling (3D CNN, RNN, Temporal Attention)
   - Ensemble multiple model predictions

4. **Evaluation:**
   - Add AUROC, precision, recall, F1-score
   - Cross-dataset evaluation for generalization
   - Error analysis notebooks

5. **Deployment:**
   - Docker containerization
   - REST API for batch processing
   - Model versioning and monitoring

---

## References

### Datasets
- **FaceForensics++:** https://github.com/ondyari/FaceForensics
- **Celeb-DF:** https://github.com/yuezunli/celeb-deepfakeforensics
- **DFDC:** https://ai.facebook.com/datasets/dfdc/

### Research Papers
- Rössler et al., "FaceForensics++: Learning to Detect Manipulated Facial Images" (ICCV 2019)
- Li et al., "Celeb-DF: A Large-scale Challenging Dataset for DeepFake Forensics" (CVPR 2020)

### Tools & Libraries
- PyTorch: https://pytorch.org/
- Streamlit: https://streamlit.io/
- OpenCV: https://opencv.org/

---

## License

This project is provided for educational and research purposes. Please ensure compliance with dataset licenses when using external deepfake datasets.

---

## Contact & Support

For questions, issues, or contributions, please refer to the documentation in `docs/project_overview.md` or review the inline code comments.

**Project Submission Date:** November 11, 2025
