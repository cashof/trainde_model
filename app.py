# app.py
import streamlit as st
import joblib
import numpy as np

# Load the model
model = joblib.load('sudais_iris_model.pkl')

# Class label mapping (adjust as per your model's classes)
class_names = {0: "setosa", 1: "versicolor", 2: "virginica"}

st.title("Sudais' Iris Classifier")

# Input sliders
sepal_length = st.slider("Sepal length", 4.0, 8.0)
sepal_width = st.slider("Sepal width", 2.0, 4.5)
petal_length = st.slider("Petal length", 1.0, 7.0)
petal_width = st.slider("Petal width", 0.1, 2.5)

# Predict
input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
prediction = model.predict(input_data)

# Convert numeric prediction to label
predicted_class = class_names.get(prediction[0], "Unknown")

# Output
st.write("Predicted class:", predicted_class)
print(model.classes_)
 