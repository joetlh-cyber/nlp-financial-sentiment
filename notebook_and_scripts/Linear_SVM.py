import os
import re
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from pathlib import Path

# 1. Data Loading & Cleaning (Consistent across group)

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "data.csv" # Kaggle: sbhatti/financial-sentiment-analysis
df = pd.read_csv(DATA_PATH)

print(f"Raw dataset shape: {df.shape}")
df = df.dropna(subset=["Sentence", "Sentiment"])
df = df.drop_duplicates(subset=["Sentence"], keep="first")
df["Sentiment"] = df["Sentiment"].str.strip().str.lower()
print(f"Cleaned dataset shape (after deduplication): {df.shape}")


def clean_standard(text: str) -> str:
    """Lowercase first so uppercase letters are preserved, keeping currency/% symbols."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-z0-9$%€£\s\-\.]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


df["Clean_Sentence"] = df["Sentence"].apply(clean_standard)

# Stratified 80/20 Split (random_state=42 for fair comparison)
X_train, X_test, y_train, y_test = train_test_split(
    df["Clean_Sentence"],
    df["Sentiment"],
    test_size=0.20,
    random_state=42,
    stratify=df["Sentiment"],
)
print(f"Training set: {len(X_train)} | Test set: {len(X_test)}\n")

# 2. Task 2.2: Baseline Linear SVM
print("=== [Task 2.2] Baseline Linear SVM ===")
base_vec = TfidfVectorizer(
    ngram_range=(1, 2), max_features=10000, sublinear_tf=True, stop_words="english"
)
X_train_tfidf = base_vec.fit_transform(X_train)
X_test_tfidf = base_vec.transform(X_test)

base_svm = LinearSVC(random_state=42, dual="auto")
base_svm.fit(X_train_tfidf, y_train)
y_pred_base = base_svm.predict(X_test_tfidf)

print(classification_report(y_test, y_pred_base, digits=4))

# 3. Task 2.3: Hyperparameter Tuning via 5-Fold Stratified GridSearchCV
print("=== [Task 2.3] Tuning Linear SVM & TF-IDF ===")
pipeline = Pipeline(
    [
        ("tfidf", TfidfVectorizer(sublinear_tf=True)),
        ("clf", LinearSVC(random_state=42, dual="auto")),
    ]
)

param_grid = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "tfidf__max_features": [8000, 15000],
    "clf__C": [0.1, 0.5, 1.0, 2.0],
    "clf__class_weight": [None, "balanced"],
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
grid = GridSearchCV(
    pipeline,
    param_grid,
    cv=cv,
    scoring="f1_macro",  # Optimize Macro F1
    n_jobs=-1,
    verbose=1,
)
grid.fit(X_train, y_train)

best_svm_pipeline = grid.best_estimator_
y_pred_tuned = best_svm_pipeline.predict(X_test)

print(f"\nBest Parameters: {grid.best_params_}")
print(f"Best 5-Fold CV Macro F1: {grid.best_score_:.4f}")
print("\n--- Tuned Linear SVM Test Classification Report ---")
print(classification_report(y_test, y_pred_tuned, digits=4))

# Comparison table (before and after)
comparison_df = pd.DataFrame(
    [
        {
            "Model": "Before Tuning (Baseline)",
            "Accuracy": round(accuracy_score(y_test, y_pred_base), 4),
            "Precision (Macro)": round(precision_score(y_test, y_pred_base, average="macro", zero_division=0), 4),
            "Recall (Macro)": round(recall_score(y_test, y_pred_base, average="macro", zero_division=0), 4),
            "F1-Score (Macro)": round(f1_score(y_test, y_pred_base, average="macro", zero_division=0), 4),
        },
        {
            "Model": "After Tuning (Champion)",
            "Accuracy": round(accuracy_score(y_test, y_pred_tuned), 4),
            "Precision (Macro)": round(precision_score(y_test, y_pred_tuned, average="macro", zero_division=0), 4),
            "Recall (Macro)": round(recall_score(y_test, y_pred_tuned, average="macro", zero_division=0), 4),
            "F1-Score (Macro)": round(f1_score(y_test, y_pred_tuned, average="macro", zero_division=0), 4),
        },
    ]
)
print("\nMODEL PERFORMANCE COMPARISON (Linear SVM)")
print(comparison_df.to_string(index=False))

# Plot & Save Confusion Matrix
labels = ["negative", "neutral", "positive"]
cm = confusion_matrix(y_test, y_pred_tuned, labels=labels)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=labels, yticklabels=labels)
plt.title("Confusion Matrix - Tuned Linear SVM")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()
plt.savefig("cm_linear_svm.png", dpi=300)
plt.show() #Close the plot to continue


# 4. Export Calibrated Model & TF-IDF Vectorizer for Streamlit app.py
os.makedirs("models", exist_ok=True)
final_tfidf = best_svm_pipeline.named_steps["tfidf"]
final_clf = best_svm_pipeline.named_steps["clf"]

calibrated_svm = CalibratedClassifierCV(final_clf, cv=5)
calibrated_svm.fit(final_tfidf.transform(X_train), y_train)

joblib.dump(calibrated_svm, "models/svm_model.pkl")
joblib.dump(final_tfidf, "models/svm_vectorizer.pkl")

print("\nSuccessfully exported:")
print("  -> models/svm_model.pkl")
print("  -> models/svm_vectorizer.pkl")
