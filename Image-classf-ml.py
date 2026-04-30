"""
Handwritten Digit Classification using SVM
Dataset: MNIST (Digits)
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn import datasets, svm, metrics
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def run_pipeline():
    # 1. Load the MNIST digits dataset
    print("Loading data...")
    digits = datasets.load_digits()

    # 2. Preprocessing
    # Flatten the images: 8x8 images become a 64-element array
    n_samples = len(digits.images)
    data = digits.images.reshape((n_samples, -1))

    # Split into train (70%) and test (30%) sets
    X_train, X_test, y_train, y_test = train_test_split(
        data, digits.target, test_size=0.3, shuffle=False
    )

    # Scale the features (Important for SVM performance)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # 3. Create and Train the Model
    # Using Support Vector Machine with an RBF kernel
    print("Training the SVM model...")
    classifier = svm.SVC(gamma=0.001)
    classifier.fit(X_train, y_train)

    # 4. Prediction and Evaluation
    print("Evaluating model...")
    predicted = classifier.predict(X_test)

    print(f"\nClassification report for classifier {classifier}:\n"
          f"{metrics.classification_report(y_test, predicted)}\n")

    # 5. Visualization of some results
    _, axes = plt.subplots(nrows=1, ncols=4, figsize=(10, 3))
    for ax, image, prediction in zip(axes, X_test, predicted):
        ax.set_axis_off()
        # Reshape back to 8x8 for display
        image = image.reshape(8, 8)
        ax.imshow(image, cmap=plt.cm.gray_r, interpolation='nearest')
        ax.set_title(f'Prediction: {prediction}')
    
    print("Displaying visualization...")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    run_pipeline()