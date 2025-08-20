Iris Classification API
Problem Description
This project implements a FastAPI application for classifying Iris flowers into three species (setosa, versicolor, virginica) based on four features: sepal length, sepal width, petal length, and petal width. The model is trained using the built-in sklearn iris dataset.
Model Choice Justification

Algorithm: RandomForestClassifier
Reasoning:

Handles non-linear relationships well
Robust to outliers
Provides probability estimates
Good performance on the iris dataset
Fast inference time