# Neuroscan AI - BRAIN TUMOR CLASSIFATION USING ResNet50

## Overview

## Overview

NeuroScan AI is a medical imaging AI system that classifies brain tumors from MRI scans using ResNet50 transfer learning. The system detects 4 tumor types with 94.50% accuracy and provides real-time predictions through a Flask web interface.

--->Brain tumor classification system using ResNet50 deep learning model.
Classifies MRI images into 4 categories: Glioma, Meningioma, No Tumor, and Pituitary.

## Dataset

- **Source:** Kaggle Brain Tumor MRI Dataset
- **Total Images:** 7210 MRI scans
- **Train:** 4760 | **Val:** 840 | **Test:** 1600
- **Classes:** Glioma, Meningioma, No Tumor, Pituitary

## Why Transfer Learning?

- Training from scratch needs millions of images
- Our dataset only 7210 images — not enough
- ResNet50 already trained on 1.2 million ImageNet images
- Pretrained weights give head start — faster convergence
- Better accuracy with less data and less training time

## Model Architecture

- **Base Model:** ResNet50 (ImageNet pretrained)
- **Custom FC Layer:** 2048 → 256 → 4 classes
- **Training Strategy:** 3-phase fine-tuning
  - Phase 1: FC layer only (lr=1e-3, 15 epochs)
  - Phase 2: Layer4 + FC (lr=1e-4, 20 epochs)
  - Phase 3: Layer3 + Layer4 + FC (lr=5e-5, 15 epochs)
- **Optimizer:** Adam
- **Loss:** CrossEntropyLoss

## Why 3-Phase Training?

- Training all layers at once destroys pretrained weights
- Phase 1: FC only — model learns basic tumor features
- Phase 2: Layer4 unfreeze — deep features fine-tuned
- Phase 3: Layer3 unfreeze — more precise tumor detection
- Each phase uses smaller learning rate — safe fine-tuning
- Result: 91% → 98% → 99% validation accuracy

## Why ResNet50?

- Deep architecture with 50 layers — captures complex MRI features
- Skip connections — prevents vanishing gradient problem
- ImageNet pretrained — already knows basic image features
- Best balance between accuracy and speed for medical imaging

## Results

| Class       | Accuracy   | Precision | Recall   | F1-Score |
| ----------- | ---------- | --------- | -------- | -------- |
| Glioma      | 80.25%     | 0.99      | 0.80     | 0.89     |
| Meningioma  | 98.00%     | 0.89      | 0.98     | 0.93     |
| No Tumor    | 99.75%     | 0.93      | 1.00     | 0.96     |
| Pituitary   | 100.00%    | 0.98      | 1.00     | 0.99     |
| **Overall** | **94.50%** | **0.95**  | **0.95** | **0.94** |

## Tech Stack

- **Deep Learning:** PyTorch, torchvision
- **Web Framework:** Flask
- **Image Processing:** Pillow
- **Visualization:** Matplotlib, scikit-learn
- **Language:** Python 3.12

## Why Flask?

- Lightweight Python web framework
- Easy to integrate with PyTorch model
- Simple routing for image upload and prediction
- Minimal setup — perfect for AI model deployment
- Ideal for prototype and demo applications

## Installation

1. Clone the repository
   git clone https://github.com/Tarakeswar-012/NeuroScan-AI.git

2. Navigate to project folder
   cd NeuroScan-AI

3. Install requirements
   pip install -r requirements.txt

## How to Run

1. Add model weights
   - Place project_1.pth in neuroscan_flask folder

2. Run Flask app
   cd neuroscan_flask
   python app.py

3. Open browser
   http://localhost:5000

4. Upload MRI image → Click Predict → Get Result!

## Project Structure

NeuroScan-AI/
├── PROJECT_1.ipynb # Training notebook

├── neuroscan_flask/

│ ├── app.py # Flask application

│ ├── requirements.txt # Dependencies

│ ├── README.md # Project documentation

│ └── templates/

│ └── index.html # Web interface
