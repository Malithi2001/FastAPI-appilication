Iris Classification API

Project Overview
This project is part of the ML Model Inference with FastAPI assignment. It offers a REST API to predict Iris flower species using a trained machine learning model.

Problem Description
      We address the Iris Species Classification problem:
          Input: Features of an Iris flower (sepal length, sepal width, petal length, petal width).
          Output: Predicted species (setosa, versicolor, virginica) along with probability estimates.

Dataset: https://www.kaggle.com/datasets/uciml/iris

Model Choice
  We trained a classification model using RandomForestClassifier, saved as model.pkl, with metadata saved as feature_names.pkl and target_names.pkl using joblib. No preprocessing (e.g., scaling) was required due to the dataset's simplicity.

API Endpoints

1. Health Check
  
  Method: GET /
  Response:
            {
      "status": "healthy",
      "message": "Iris Species Prediction API is running"
    }

2. Prediction

  Method: POST /predict
  Request Body:
    {
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}

  Response:
    {
  "prediction": "setosa",
  "probabilities": {
    "setosa": 1.0,
    "versicolor": 0.0,
    "virginica": 0.0
  }
}

3. Model Info

   Method: GET /model-info
   Response:
     {
  "model_type": "RandomForestClassifier",
  "problem_type": "classification",
  "features": ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]
}

Project Structure
  ├── main.py
├── model.pkl
├── feature_names.pkl
├── target_names.pkl
├── requirements.txt
└── README.md
├── train_model.ipynb
