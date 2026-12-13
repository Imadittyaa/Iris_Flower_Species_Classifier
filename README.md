# 🌸 Iris Flower Species Classifier (Streamlit Web App)

An interactive machine learning web application built with **Scikit-Learn** and **Streamlit** that classifies Iris flowers into **Setosa**, **Versicolor**, or **Virginica** from four botanical measurements (`sepal length`, `sepal width`, `petal length`, and `petal width` in centimeters).

---

## Project Structure
```text
Iris_Classifier_App/
├── app.py                  # Streamlit interface with input validation & prediction
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation & model card
├── screenshots/
│   ├── valid_input.png     # Screenshot 1: Valid prediction output
│   └── invalid_input.png   # Screenshot 2: Graceful error handling on invalid input
└── model/
    └── iris_model.joblib   # Saved Scikit-Learn Pipeline (StandardScaler + KNN)
```

## Local Setup & Running
1. Install dependencies:
Bash
```
pip install -r requirements.txt
```
2. Run the Streamlit app:
Bash
```
streamlit run app.py
```

## Model Card: Iris Species Classifier
1. ### Purpose & Intended Use
* **Model Type:** Supervised DecisionTreeClassifier (Scikit-Learn, saved via joblib). No feature scaling is required since axis-aligned threshold splits operate directly on raw centimeter measurements.

* **Primary Use Case:** Educational demonstration of tabular classification, input validation, and web deployment for predicting Iris flower species from morphological measurements.

2. ### Training & Evaluation Data
* **Dataset:** UCI / Scikit-Learn Iris Dataset (150 total samples, 50 per class across 3 species: Iris setosa, Iris versicolor, and Iris virginica).

* **Split:** Stratified 80/20 train-test split (120 training samples, 30 test samples, random_state=42).

* **Input Features (4 numeric features in cm):**

1. sepal_length (cm)
2. sepal_width (cm)
3. petal_length (cm)
4. petal_width (cm)

3. ### Evaluation Metrics (30 Test Samples)
* **Baseline (Stratified Most-Frequent DummyClassifier):** 33.33% accuracy

* **Trained Model Test Accuracy:** Strong generalization across both training and test splits (fill in your exact dt_model.score(X_train, y_train) and dt_model.score(X_test, y_test) values, e.g., 96.67% test accuracy)

* **Behavior:** Isolates Setosa cleanly at the root split (petal_length <= 2.45 cm) and separates Versicolor and Virginica via petal width/length thresholds.

4. ### Known Limitations
* **Small Dataset Size (n = 150):** Trained on only 150 historical specimens collected from a single region (Gaspé Peninsula), which limits generalization to environmental or geographic variations.

* **Closed-Set 3-Class Assumption:** Any valid numeric input within 0.1–30 cm is forced into one of the three Iris classes, even if the measurements belong to a completely different flower species.

* **Axis-Aligned Step Boundaries & High Variance:** Decision trees partition feature space using rectangular, axis-aligned threshold rules (feature <= threshold), making predictions sensitive to small measurement changes near split boundaries (especially between Versicolor and Virginica) and prone to overfitting if tree depth is unconstrained.

5. ### Where It Should Not Be Used
* **Botanical Research or Field Taxonomy:** Not reliable for professional plant identification, biodiversity surveys, or distinguishing other Iris species beyond the three classic varieties.

* **High-Stakes or Automated Production Pipelines:** Not suitable for commercial agricultural grading or automated decision systems without retraining on a larger, multi-region dataset and implementing out-of-distribution detection.

## Application Screenshots
1. Valid Input Prediciton
   <img width="1366" height="768" alt="Screenshot (62)" src="https://github.com/user-attachments/assets/a517e153-b990-477b-90a9-e53768ceaab6" />

2. Invalid/Empty Input Handling
   <img width="1366" height="768" alt="Screenshot (63)" src="https://github.com/user-attachments/assets/6edb309e-8978-4e0f-99ca-164547bc18e0" />

