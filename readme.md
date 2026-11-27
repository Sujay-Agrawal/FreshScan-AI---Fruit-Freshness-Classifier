# 🍎 FreshScan AI - Fruit Freshness Classifier

An end-to-end Deep Learning application that classifies fruits as **Fresh** or **Rotten** using a custom Convolutional Neural Network (CNN). This project includes the model training pipeline (via Jupyter Notebook) and a sleek, interactive web interface built with Streamlit.

## 🚀 Overview

FreshScan AI is designed to help reduce food waste and improve food safety by providing an automated, instant quality assessment of fruits. Users can simply upload an image of a fruit, and the model predicts whether it is safe to eat or past its prime, along with a confidence score.

## 📊 Dataset

The model was trained using the **[Fruits Fresh and Rotten for Classification](https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification)** dataset from Kaggle.

- **Total Images:** ~13,600 (Train + Test)
- **Original Classes:** 6 (freshapples, freshbanana, freshoranges, rottenapples, rottenbanana, rottenoranges)
- **Binary Conversion:** The 6 classes were programmatically mapped into **2 classes** (`Fresh` and `Rotten`) for binary classification.
    - **Training Set:** 8,721 images
    - **Validation Set:** 2,180 images
    - **Test Set:** 2,698 images

## 🧠 Model Architecture

The model is a custom Sequential CNN built with TensorFlow/Keras. 

**Preprocessing & Augmentation:**
- Normalization (pixel values scaled to `0-1`)
- Data Augmentation applied to the training set (Random Flip, Random Rotation, Random Zoom) to prevent overfitting.

**Architecture Details:**
1. **Conv2D:** 32 filters, 3x3 kernel, ReLU activation
2. **MaxPooling2D:** 2x2
3. **Conv2D:** 64 filters, 3x3 kernel, ReLU activation
4. **MaxPooling2D:** 2x2
5. **Conv2D:** 128 filters, 3x3 kernel, ReLU activation
6. **MaxPooling2D:** 2x2
7. **Flatten**
8. **Dense:** 128 units, ReLU activation
9. **Output Dense:** 1 unit, Sigmoid activation (for binary classification)

**Training Setup:**
- **Optimizer:** Adam
- **Loss Function:** Binary Crossentropy
- **Epochs:** 20 (with Early Stopping, patience=3)
- **Callbacks:** `RestoreBestWeights=True` to save the best performing epoch.

## 🏆 Results

After training and evaluating on the unseen test set, the model achieved excellent performance:

- **Test Accuracy:** `97.55%`
- **Test Loss:** `0.0668`

The training curves demonstrated stable convergence with no severe overfitting, thanks to the data augmentation and early stopping mechanisms.

## 📁 Project Structure

```text
fruit-freshness-classifier/
│
├── CNN_Project.ipynb                  # Jupyter Notebook containing data prep, training, and evaluation
├── fruit_classificatio-model.keras    # The final trained Keras model file
├── app.py                             # The Streamlit web application UI
├── requirements.txt                   # Python dependencies
└── README.md                          # Project documentation (this file)