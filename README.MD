# Skin Cancer Detection using Deep Learning

This project provides a web-based application to classify skin lesions as either **Benign** (non-cancerous) or **Malignant** (cancerous) using a Convolutional Neural Network (CNN). The application is built with Streamlit, and the model is trained using TensorFlow/Keras.

![Application Screenshot](./Screenshot.png)

## 📋 Table of Contents
- [Skin Cancer Detection using Deep Learning](#skin-cancer-detection-using-deep-learning)
  - [📋 Table of Contents](#-table-of-contents)
  - [📖 About the Project](#-about-the-project)
    - [Technology Stack](#technology-stack)
  - [🖼️ Dataset](#️-dataset)
  - [🧠 Model Architecture](#-model-architecture)
  - [🚀 Getting Started](#-getting-started)
    - [Prerequisites](#prerequisites)
    - [Installation](#installation)
  - [🖥️ Usage](#️-usage)
  - [🏋️ Training](#️-training)
  - [📁 File Structure](#-file-structure)
  - [📜 License](#-license)

## 📖 About the Project

The goal of this project is to provide a simple and accessible tool for preliminary skin cancer screening. Users can upload an image of a skin lesion, and the deep learning model will predict the probability of it being malignant.

**Disclaimer:** This tool is for educational purposes only and is **not a substitute for professional medical diagnosis**. Always consult a qualified healthcare professional for any health concerns.

### Technology Stack
- **Backend & ML:** Python, TensorFlow, Keras, Scikit-learn
- **Web Framework:** Streamlit
- **Data Handling:** Pandas, NumPy
- **Image Processing:** Pillow

## 🖼️ Dataset

The model was trained on a dataset of skin lesion images, categorized into two classes:
- **Benign**: Non-cancerous moles or lesions.
- **Malignant**: Cancerous lesions.

The data is organized into `train` and `test` sets, located in the `data/` directory.

- **Training Data:** `data/train/` - Contains 11,879 images across both classes.
- **Testing Data:** `data/test/` - Contains 2,000 images across both classes.

Data augmentation techniques (rotation, zoom, shifts, flips) were applied to the training set to improve model generalization.

## 🧠 Model Architecture

A sequential Convolutional Neural Network (CNN) was built and trained for this binary classification task. The architecture is as follows:

1.  **Conv2D Layer**: 32 filters, (3x3) kernel, ReLU activation
2.  **MaxPooling2D Layer**: (2x2) pool size
3.  **Conv2D Layer**: 64 filters, (3x3) kernel, ReLU activation
4.  **MaxPooling2D Layer**: (2x2) pool size
5.  **Conv2D Layer**: 128 filters, (3x3) kernel, ReLU activation
6.  **MaxPooling2D Layer**: (2x2) pool size
7.  **Flatten Layer**
8.  **Dense Layer**: 512 units, ReLU activation
9.  **Dropout Layer**: Rate of 0.3 to prevent overfitting
10. **Dense Layer (Output)**: 1 unit, Sigmoid activation

The model was compiled with the `Adam` optimizer and `binary_crossentropy` loss function. The final trained model is saved in `skin_cancer_model.h5`.

## 🚀 Getting Started

Follow these instructions to set up and run the project locally.

### Prerequisites

- Python 3.8+
- pip (Python package installer)

### Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/your-username/skin-cancer-detection.git
    cd skin-cancer-detection
    ```

2.  **Create and activate a virtual environment (recommended):**
    ```bash
    # For macOS/Linux
    python3 -m venv venv
    source venv/bin/activate

    # For Windows
    python -m venv venv
    .\venv\Scripts\activate
    ```

3.  **Install the required dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## 🖥️ Usage

Once the installation is complete, you can run the Streamlit web application.

1.  **Start the app:**
    ```bash
    streamlit run app.py
    ```

2.  **Open your browser:**
    Navigate to the local URL provided by Streamlit (usually `http://localhost:8501`).

3.  **Make a prediction:**
    - Click the "Browse files" button or drag and drop an image of a skin lesion.
    - The application will display the image and the model's prediction ("Benign" or "Malignant") along with a confidence score.

## 🏋️ Training

The complete model training process is documented in the `train.ipynb` Jupyter Notebook. To retrain the model or experiment with different architectures:

1.  **Ensure you have Jupyter Notebook installed:**
    ```bash
    pip install jupyterlab
    ```
2.  **Launch Jupyter:**
    ```bash
    jupyter lab
    ```
3.  Open and run the cells in `train.ipynb`. The notebook covers:
    - Data loading and preprocessing
    - Model definition
    - Training and evaluation
    - Saving the final model

## 📁 File Structure

```
.
├── app.py                  # The Streamlit web application
├── skin_cancer_model.h5    # Pre-trained Keras model
├── train.ipynb             # Jupyter Notebook for model training
├── requirements.txt        # Python dependencies
├── data/
│   ├── train/              # Training images (Benign & Malignant)
│   └── test/               # Testing images (Benign & Malignant)
├── README.MD               # This file
└── LICENSE                 # Project license
```

## 📜 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
