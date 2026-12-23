# ----------------------------------------------------------------------------------------------------------------------
# Begin of Part 1: Sentiment Analysis using Logistic Regression (Base Model)
# Step 1: Import Libraries
import pandas as pd
# import numpy as np

# Dataset splitting
from sklearn.model_selection import train_test_split

# Text vectorization
from sklearn.feature_extraction.text import TfidfVectorizer

# Machine learning algorithm
from sklearn.linear_model import LogisticRegression

# Model evaluation
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from pathlib import Path
import matplotlib.pyplot as plt

# Step 2: Load Datasets
# Load dataset
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "data.csv"
df = pd.read_csv(DATA_PATH）

# Display dataset information
print("Dataset Information")
print("-------------------")
print("Total Records:", len(df))
print("\nDataset Preview:")
print(df.head())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check sentiment distribution
print("\nSentiment Distribution:")
print(df['Sentiment'].value_counts())

# Step 3: Data Preparation
# Remove records with missing values
df = df.dropna(subset=['Sentence', 'Sentiment'])

# Convert text to string
df['Sentence'] = df['Sentence'].astype(str)

# Remove unnecessary leading/trailing spaces
df['Sentence'] = df['Sentence'].str.strip()

# Define input features and target labels
X = df['Sentence']
y = df['Sentiment']
print("\nData Preparation Completed")
print("Total Records:", len(df))

# Step 4: Data Preparation
# Split dataset into training and testing sets

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nDataset Splitting")
print("-----------------")
print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

# Step 5: TF-IDF Vectorisation
tfidf = TfidfVectorizer(
    stop_words='english',
    ngram_range=(1, 2),
    max_features=10000,
    sublinear_tf=True
)

# Transform training dataset
X_train_tfidf = tfidf.fit_transform(X_train)

# Transform testing dataset
X_test_tfidf = tfidf.transform(X_test)

print("\nTF-IDF Vectorisation")
print("--------------------")
print("Training Feature Shape:", X_train_tfidf.shape)
print("Testing Feature Shape:", X_test_tfidf.shape)

# Step 6: Train the Logistic Regression Model
# Initialize Logistic Regression model

lr_model = LogisticRegression(
    max_iter=2000,
    random_state=42
)

# Train the model
lr_model.fit(X_train_tfidf, y_train)
print("\nLogistic Regression Model Training Completed")

# Step 7: Perform Sentiment Prediction
# Predict sentiment using testing dataset

y_pred = lr_model.predict(X_test_tfidf)

# Display sample predictions
print("\nSample Sentiment Predictions")
print("----------------------------")

for i in range(10):
    print("Sentence:", X_test.iloc[i])
    print("Actual Sentiment:", y_test.iloc[i])
    print("Predicted Sentiment:", y_pred[i])
    print("----------------------------")

# Step 8: Evaluate Model Performance
# Calculate model accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Performance")
print("-----------------")
print("Accuracy:", round(accuracy * 100, 2), "%")

# Generate classification report

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred
))

# Generate confusion matrix
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=['negative', 'neutral', 'positive']
)

# Display confusion matrix
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=['Negative', 'Neutral', 'Positive']
)

disp.plot(cmap='Blues')
plt.title("Logistic Regression - Confusion Matrix")
plt.show()

# End of Part 1: Sentiment Analysis using Logistic Regression (Baseline Model)
# ----------------------------------------------------------------------------------------------------------------------

# Begin of Part 2: Sentiment Analysis using Logistic Regression (Tuned Model)
# The base model will be tuned using GridSerchCV from sklearn library
from sklearn.model_selection import GridSearchCV

# Define hyperparameters for tuning
param_grid = {

    'C': [0.1, 1, 10],

    'class_weight': [None, 'balanced'],

    'ngram_range': [(1, 1), (1, 2)],

    'max_features': [5000, 10000]

}

# Create machine learning pipeline
from sklearn.pipeline import Pipeline
pipeline = Pipeline([

    ('tfidf', TfidfVectorizer(
        stop_words='english',
        sublinear_tf=True
    )),

    ('classifier', LogisticRegression(
        max_iter=2000,
        random_state=42
    ))

])

# Define parameter combinations
param_grid = {
    'tfidf__ngram_range': [
        (1, 1),
        (1, 2)
    ],
    'tfidf__max_features': [
        5000,
        10000
    ],
    'classifier__C': [
        0.1,
        1,
        10
    ],
    'classifier__class_weight': [
        None,
        'balanced'
    ]
}

# Initialise GridSearchCV
grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=5,
    scoring='f1_macro',
    n_jobs=-1,
    verbose=1
)
print("\nStarting Hyperparameter Tuning...")

# Train and evaluate different parameter combinations
grid_search.fit(X_train, y_train)
print("\nHyperparameter Tuning Completed")

# Display best hyperparameters
print("\nBest Hyperparameters")
print("--------------------")
print(grid_search.best_params_)

# Display the best cross-validation score
print("\nBest Cross-Validation Macro F1-score:")
print(round(grid_search.best_score_, 4))

# Retrieve the best model
best_model = grid_search.best_estimator_

# Predict using the testing dataset
y_pred_tuned = best_model.predict(X_test)

# Calculate accuracy
tuned_accuracy = accuracy_score(
    y_test,
    y_pred_tuned
)
print("\nTuned Model Performance")
print("-----------------------")
print("Accuracy:",
      round(tuned_accuracy * 100, 2), "%")

# Generate classification report
print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred_tuned
))

# Generate confusion matrix
cm_tuned = confusion_matrix(
    y_test,
    y_pred_tuned,
    labels=['negative', 'neutral', 'positive']
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm_tuned,
    display_labels=['Negative', 'Neutral', 'Positive']
)

disp.plot(cmap='Greens')
plt.title("Tuned Logistic Regression - Confusion Matrix")
plt.show()

# Compare baseline and tuned models
baseline_accuracy = accuracy_score(
    y_test,
    y_pred
)

baseline_report = classification_report(
    y_test,
    y_pred,
    output_dict=True
)

tuned_report = classification_report(
    y_test,
    y_pred_tuned,
    output_dict=True
)

# Create comparison table
comparison = pd.DataFrame({
    'Performance Metric': [
        'Accuracy',
        'Macro Precision',
        'Macro Recall',
        'Macro F1-score'
    ],

    'Baseline Model': [
        baseline_accuracy,
        baseline_report['macro avg']['precision'],
        baseline_report['macro avg']['recall'],
        baseline_report['macro avg']['f1-score']
    ],

    'Tuned Model': [
        tuned_accuracy,
        tuned_report['macro avg']['precision'],
        tuned_report['macro avg']['recall'],
        tuned_report['macro avg']['f1-score']
    ]
})

print("\nModel Performance Comparison")
print("---------------------------")
print(comparison.to_string(index=False))

# End of Part 2: Sentiment Analysis using Logistic Regression (Tuned Model)
# ----------------------------------------------------------------------------------------------------------------------

# Begin of Part 3: Saving the best trained model
# Save the best trained model to avoid retraining the model
# This is for Assignment 2.4 Model Deployment
# This model will then be used to testing purpose under load_model_and_testing.py
import joblib

joblib.dump(
    best_model,
    'sentiment_logistic_regression.pkl'
)

print("\nModel successfully saved!")

# End of Part 3: Saving the best trained model
# ----------------------------------------------------------------------------------------------------------------------
