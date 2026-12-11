# 🍎 Fruit Classification Using CNN

## 📌 Project Overview
Fruit Classification is a Deep Learning project that identifies different types of fruits from images using a Convolutional Neural Network (CNN).

The model is trained to classify fruit images into five categories and predict the fruit name with its confidence score.

## 🎯 Fruit Categories
- Apple
- Banana
- Mango
- Orange
- Grape

## 🛠️ Technologies Used
- Python
- TensorFlow
- Keras
- OpenCV
- NumPy
- Matplotlib
- Google Colab

## 🧠 Model Architecture
The CNN model consists of:
- Convolutional Layers
- Max Pooling Layers
- Flatten Layer
- Dense Layers
- Softmax Activation Function

## ⚙️ Image Preprocessing
- Resize images to 64 × 64 pixels.
- Convert images into RGB format.
- Normalize pixel values between 0 and 1.

## 🚀 Model Training
- Dataset divided into training and testing folders.
- CNN model trained for 20 epochs.
- Adam optimizer used.
- Sparse Categorical Crossentropy used as the loss function.
- Model performance evaluated using accuracy.

## 📂 Project Structure

```text
Fruit-Classification/
│
├── Fruit_Classification.py
├── README.md
└── requirements.txt
```

## ▶️ How to Run

1. Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

2. Install required libraries:

```bash
pip install -r requirements.txt
```

3. Open the Python file:

```bash
python Fruit_Classification.py
```

**Note:** Make sure the fruit dataset is downloaded and extracted into the required `train` and `test` folders before running the program.

## 📊 Output
The model predicts the fruit category and displays the confidence percentage for an uploaded image.

## 👨‍💻 Author
**Janardhan Kammari**

B.Tech – Computer Science and Engineering
