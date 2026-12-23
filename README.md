<div align="center">

# 🚶 Human Activity Recognition

### Standing vs Walking classification with MobileNetV2 and Transfer Learning

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Colab](https://img.shields.io/badge/Google_Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)

[Overview](#-overview) •
[Dataset](#-dataset) •
[Architecture](#-model-architecture) •
[Evaluation](#-evaluation) •
[Video Inference](#-video-inference) •
[Quick Start](#-quick-start) •
[Roadmap](#-roadmap)

</div>

---

## 📌 Overview

A deep learning system that classifies human activity as **Standing** or **Walking** using an ImageNet-pretrained **MobileNetV2**. The trained model also runs on video, showing the predicted activity and confidence score on each frame.

| 🎯 Classes | 🧠 Backbone | 🖼️ Images | 📐 Input |
|:---:|:---:|:---:|:---:|
| **2** | **MobileNetV2** | **200** | **224 × 224** |

### Objectives

- Apply Transfer Learning with a pretrained CNN
- Prepare and preprocess an image dataset
- Train, validate and evaluate the classifier
- Predict activities on video input
- Display extracted frames grouped by activity

## 🧰 Tech Stack

| Technology | Purpose |
|---|---|
| **Python** | Programming language |
| **TensorFlow / Keras** | Deep learning framework |
| **MobileNetV2** | Pretrained CNN architecture |
| **OpenCV** | Video processing and frame extraction |
| **NumPy** | Numerical operations |
| **Matplotlib** | Data visualization |
| **Scikit-learn** | Model evaluation |
| **Google Colab** | Development and training environment |

## 📂 Dataset

**[POLAR: Posture-Level Action Recognition Dataset](https://data.mendeley.com/datasets/hvnsh7rwz7)** contains annotated human posture and activity images. It is downloaded and extracted directly in Colab, and images are selected using their annotation files.

| Class ID | Activity | Training | Validation |
|:---:|---|:---:|:---:|
| 6 | 🧍 Standing | 80 | 20 |
| 8 | 🚶 Walking | 80 | 20 |
| | **Total** | **160** | **40** |

<details>
<summary><b>View dataset folder structure</b></summary>

```text
activity_dataset/
├── train/
│   ├── standing/
│   └── walking/
└── validation/
    ├── standing/
    └── walking/
```

</details>

## 🧠 Model Architecture

The pretrained convolutional layers are frozen at first, and a custom classification head is added on top.

```mermaid
flowchart TD
    A["Input Image<br/>224 × 224 × 3"] --> B["Image Augmentation"]
    B --> C["MobileNetV2<br/>ImageNet weights"]
    C --> D["Global Average Pooling"]
    D --> E["Dropout 0.3"]
    E --> F["Dense: 2 units + Softmax"]
    F --> G{"Prediction"}
    G --> H["🧍 Standing"]
    G --> I["🚶 Walking"]
```

### Training Configuration

| Setting | Initial Training | Fine-Tuning |
|---|:---:|:---:|
| Epochs | Up to 20 | Up to 10 |
| Learning rate | `0.001` | `0.00001` |
| Optimizer | Adam | Adam |

**Batch size:** 16 · **Loss:** Sparse Categorical Crossentropy · **Metric:** Accuracy

Early stopping and model checkpointing help control overfitting and keep the best validation model.

### Data Augmentation

`Random Horizontal Flip` `Random Rotation` `Random Zoom` `Random Contrast`

These transformations are applied during training to improve generalization.

## 📊 Evaluation

The notebook evaluates the model on the separate validation set and generates:

- Accuracy, Precision, Recall and F1-score
- Confusion matrix
- Training and validation accuracy and loss curves

<!-- After running the notebook, fill in your real results and remove these comment markers.

| Accuracy | Precision | Recall | F1-score |
|:---:|:---:|:---:|:---:|
|  |  |  |  |

![Training history](outputs/training_history.png)
![Confusion matrix](outputs/confusion_matrix.png)
-->

## 🎥 Video Inference

```mermaid
flowchart LR
    A["Load model"] --> B["Read frame"]
    B --> C["Resize and<br/>preprocess"]
    C --> D["Predict"]
    D --> E["Smooth with<br/>rolling average"]
    E --> F["Overlay label<br/>and confidence"]
    F --> G["Save video"]
```

**Sample overlay format** (illustrative values):

```text
Activity: Walking
Confidence: 94.25%
```

The processed video can be played inside Colab. Frames are also grouped by predicted activity, so you can review representative **Standing** and **Walking** examples.

## 🚀 Quick Start

**1. Clone the repository**

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Human-Activity-Recognition
```

**2. Install dependencies**

```bash
pip install tensorflow opencv-python scikit-learn matplotlib seaborn
```

**3. Run the notebook**

Open `notebook/Human_Activity_Recognition.ipynb` in Google Colab and run the cells in order. It prepares the data, trains and fine-tunes the model, evaluates it and runs video inference.

## 🗂️ Project Structure

```text
Human-Activity-Recognition/
├── notebook/
│   └── Human_Activity_Recognition.ipynb
├── models/
│   └── human_activity_model.keras
├── outputs/
│   ├── activity_output.mp4
│   ├── confusion_matrix.png
│   └── training_history.png
├── README.md
└── requirements.txt
```

## 🚧 Limitations

- Supports only two classes: Standing and Walking
- Predicts each frame independently, with temporal smoothing to reduce fluctuations
- Does not explicitly learn motion patterns across frames
- Depends on dataset quality, image diversity and video conditions
- Uses a small validation set, so results should be interpreted with care

## 🔭 Roadmap

- [ ] Add Sitting and Lying Down classes
- [ ] Explore video-based action recognition with MoViNet
- [ ] Improve dataset size and diversity
- [ ] Add real-time webcam inference
- [ ] Add person detection and tracking
- [ ] Build a web interface for video analysis

## ✅ Conclusion

This project covers the complete deep learning workflow, from dataset preparation and Transfer Learning to evaluation and video inference. It provides a foundation for more advanced video understanding applications.

---

<div align="center">

**Developed as part of the EyeROV Interview Assessment**

</div>
