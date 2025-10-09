# AuditionAugmentee

## 🎯 Project Context

AuditionAugmentee is an initiative focused on building personalized models for Head-Related Transfer Function (HRTF) generation. The project's core aim is to enable accurate, individualized HRTF prediction using deep learning, without relying on costly and labor-intensive measurements in anechoic chambers.

### The Challenge
Traditional HRTF measurements require expensive anechoic chambers and time-intensive procedures. This project addresses the limited data availability by developing AI models that predict personalized HRTFs from anthropometric measurements, enabling accessible spatial audio for obstacle detection and navigation assistance.

### Project Objectives
1. **Implement and evaluate existing HRTF modeling methods** using deep learning
2. **Develop methodologies to overcome data scarcity** through regularization and architecture improvements
3. **Create a working demonstrator** with indoor video and spatialized sound signaling obstacle presence and proximity (Partially done client ready but no live video demo)

---

## 🚀 Quickstart

### Prerequisites
- Python 3.12 or higher (as of 18th of June, tensorflow doesn't support Python 3.13 so stay on 3.12 if possible)
- [uv](https://docs.astral.sh/uv/) package manager

### Setup Environment

1. **Clone the repository:**
   ```bash
   git clone https://github.com/PyroPyramid/AuditionAugmentee.git
   cd AuditionAugmentee
   ```

2. **Install dependencies using uv:**
   ```bash
   uv sync
   ```

3. **Activate the virtual environment:**
   ```bash
   source .venv/bin/activate  # On Linux/macOS
   # or
   .venv\Scripts\activate     # On Windows
   ```

---

## 📁 Project Architecture

The project is organized into specialized modules for different aspects of the assistive technology pipeline:

**Core Components:**
- **HRTF Processing Engine** (`src/client/hrtf_processor.py`) - Handles spatial audio processing, SOFA file loading, and real-time HRTF application
- **Interactive Testing Interface** (`src/client/hrtf_tester.py`) - GUI application for testing and validating HRTF models with visual feedback
- **Machine Learning Pipeline** (`src/code/`) - Data engineering and CNN training for HRTF prediction from anthropometric data, along with a notebook for example testing

**Data Management:**
- **CIPIC Database Integration** - Anthropometric measurements and HRTF ground truth data
- **Ear Photo Processing** - Computer vision feature extraction from ear images  
- **Model Persistence** (`saves/`) - Trained model checkpoints and evaluation results

**Configuration System:**
- **Path Management** (`configs/paths.py`) - Centralized data and model path configuration
- **Dependency Management** (`pyproject.toml`) - Python environment with TensorFlow/Keras, OpenCV, and spatial audio libraries

---

## 📊 Data Setup

The project uses the **CIPIC HRTF Database** containing HRTF measurements, anthropometric data, and ear photos. Extract any compressed data and ensure paths match `configs/paths.py`:

 If you are using this code, make sure to manually download the data folder (containing ear.zip, etc.) and place it inside the following directory: AuditionAugmentee/src/code

Key datasets:
- **Anthropometric measurements** (`anthro.mat`) - Physical characteristics for HRTF prediction
- **HRTF ground truth data** - Spatial audio filter coefficients  
- **Ear photos** - Visual features for computer vision processing

---

## 🎯 Training Pipeline

### 1. Feature Engineering
```bash
python src/code/prepare_training_data.py
```
Extracts anthropometric features and processes ear photos for CNN input.

### 2. Model Training
```bash
jupyter notebook src/code/CNN_DNN_1ear.ipynb
```
Trains CNN to predict HRTF coefficients from anthropometric data using regularization techniques to address data scarcity.


### 3. Optimization of hyperparameters
```bash
jupyter notebook src/code/Optimization_model.ipynb
```
Tunes model architecture and training parameters (e.g., number of layers, learning rate, dropout) using Optuna to improve prediction accuracy and generalization.


### 4. Evaluation
Models are evaluated on spatial audio accuracy with automatic checkpoint saving to `saves/`.

---

## 🎧 Testing & Validation

### HRTF Tester GUI
```bash
python src/client/hrtf_tester.py
```
Interactive radar interface for testing spatial audio models. Load SOFA files, position sounds in 3D space, and validate HRTF processing with real-time feedback.

---

## 🔧 Key Technologies

- **TensorFlow/Keras** - CNN training for HRTF prediction
- **OpenCV** - Computer vision for ear photo processing  
- **SOFAR** - SOFA file format support for spatial audio
- **SoundDevice/SoundFile** - Real-time audio I/O processing

---

## 🎯 Expected Deliverables

Following the CEA-LIST project specifications:
1. **Commented code implementation** (Jupyter notebooks and Python modules)
2. **Video demonstrator** showing obstacle detection with spatialized audio feedback
3. **Experimental dataset** developed during the project
4. **Model evaluation** comparing different HRTF prediction approaches

---

## 📚 References

- [HRTF CNN Implementation](https://github.com/codyjhsieh/HRTFCNN)
- [Neural IIR Field Processing](https://github.com/merlresearch/neural-IIR-field)
- [HRTF Modeling Research](https://www.mdpi.com/2076-3417/8/11/2180/pdf)
- [Advanced HRTF Techniques](https://arxiv.org/pdf/2402.17907)

---
