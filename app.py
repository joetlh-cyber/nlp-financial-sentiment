import os
import re
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Financial News Sentiment Classifier",
    layout="centered",
)

# ==============================================================================
# Model Registry (Exact filenames matching all 3 group members' exports)
# Index 0 is the Default Champion Model shown to the lecturer upon opening.
# ==============================================================================
MODEL_REGISTRY = {
    " Linear SVM (Best Model - Tuned Champion)": {
        "type": "pair",
        "model_path": "models/svm_model.pkl",
        "vec_path": "models/svm_vectorizer.pkl",
        "cleaner": "standard",
        "owner": "Joe, Tan Liang Hooi",
        "notes": "Calibrated LinearSVC with TF-IDF (1,2)-grams — Highest Test Macro F1.",
    },
    " Logistic Regression (Tuned Pipeline)": {
        "type": "pipeline",
        "model_path": "models/sentiment_logistic_regression.pkl",
        "vec_path": None,
        "cleaner": "strip_only",
        "owner": "AUGUSTINE YEE TZU HAO ",
        "notes": "End-to-end scikit-learn Pipeline (TF-IDF + Logistic Regression, GridSearchCV tuned).",
    },
    " Multinomial Naive Bayes (Tuned)": {
        "type": "pair",
        "model_path": "models/final_classifier.pkl",
        "vec_path": "models/final_tfidf_vectorizer.pkl",
        "cleaner": "nb_legacy",
        "owner": "REHAB OMER ABDALLA ABDELKAREEM",
        "notes": "MultinomialNB with alpha=0.01 & (1,2)-grams (Test Accuracy: 70.99%, Macro F1: 0.6101).",
    },
}


def clean_standard(text: str) -> str:
    """Standard cleaning: lowercase first, keep financial symbols ($, %, €, £)."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-z0-9$%€£\s\-\.]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_nb_legacy(text: str) -> str:
    """Matches Member 3's original notebook cleaning function for exact .pkl compatibility."""
    text = re.sub(r"http\S+|www\S+|https\S+", "", str(text))
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-z0-9$%€£\s\-\.]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = str(text).lower()
    return text


def apply_cleaner(text: str, cleaner_mode: str) -> str:
    if cleaner_mode == "standard":
        return clean_standard(text)
    elif cleaner_mode == "nb_legacy":
        return clean_nb_legacy(text)
    return str(text).strip()


@st.cache_resource
def load_model_bundle(model_path: str, vec_path: str = None):
    model = joblib.load(model_path)
    vectorizer = joblib.load(vec_path) if (vec_path and os.path.exists(vec_path)) else None
    return model, vectorizer

# Sidebar: Model Selector & Info
with st.sidebar:
    st.header(" Model Configuration")
    selected_label = st.selectbox(
        "Active Classification Model:",
        options=list(MODEL_REGISTRY.keys()),
        index=0,  # Defaults to Champion Model
    )
    meta = MODEL_REGISTRY[selected_label]
    st.caption(f"**Owner:** {meta['owner']}")
    st.info(meta["notes"])

    st.divider()
    st.markdown("**Dataset:** Kaggle Financial Sentiment Analysis")
    st.markdown("**Classes:** `Positive`, `Neutral`, `Negative`")
    st.markdown("**Module:** CT806-3-M-NLP")

# Main Interface
st.title("Financial News Sentiment Analyzer")
st.markdown(
    f"Active Model: **{selected_label}** *(switch models in the left sidebar)*"
)

SAMPLES = {
    "Custom Input": "",
    "Positive (Shares / BUY)": "The company's strong financial performance and growing revenue make its shares an attractive BUY opportunity.",
    "Negative (Shares / SELL)": "The company is facing declining profits, increasing debt and weak market demand. Investors should SELL their shares.",
    "Neutral (Shares / HOLD)": "The company's financial performance remains stable, and investors are advised to HOLD their existing shares.",
    "Quarterly Revenue Report": "The company reported revenue of RM500 million this quarter, compared with RM480 million in the previous quarter.",
    "Product Review (Positive)": "This smartphone delivers outstanding performance, has an excellent camera, and offers great value for money.",
    "Earnings Beat": "The company's revenue exceeded expectations this quarter.",
}

if "news_input" not in st.session_state:
    st.session_state.news_input = SAMPLES["Positive (Shares / BUY)"]


def on_sample_change():
    choice = st.session_state.sample_selector
    if choice != "Custom Input":
        st.session_state.news_input = SAMPLES[choice]


st.selectbox(
    "Select a sample sentence or type your own below:",
    options=list(SAMPLES.keys()),
    index=1,
    key="sample_selector",
    on_change=on_sample_change,
)

user_text = st.text_area(
    "Enter Financial Statement / Headline:",
    key="news_input",
    height=120,
    placeholder="Type or paste a financial news sentence here...",
)

if st.button("Predict Sentiment", type="primary"):
    if not user_text.strip():
        st.warning("Please enter a sentence before running prediction.")
    elif not os.path.exists(meta["model_path"]):
        st.error(
            f"Model file `{meta['model_path']}` not found in repository. "
            "Please upload the `.pkl` file to the `models/` folder or switch models in the sidebar."
        )
    else:
        try:
            model, vectorizer = load_model_bundle(meta["model_path"], meta["vec_path"])
            cleaned = apply_cleaner(user_text, meta["cleaner"])

            if meta["type"] == "pair":
                if vectorizer is None:
                    st.error(f"Vectorizer file `{meta['vec_path']}` not found.")
                    st.stop()
                features = vectorizer.transform([cleaned])
                prediction = model.predict(features)[0]
                probs = model.predict_proba(features)[0] if hasattr(model, "predict_proba") else None
            else:
                # End-to-end Pipeline (Member 1)
                prediction = model.predict([cleaned])[0]
                probs = model.predict_proba([cleaned])[0] if hasattr(model, "predict_proba") else None

            st.subheader("Prediction Result")
            if str(prediction).lower() == "positive":
                st.success(f"**Market Sentiment: {str(prediction).upper()}** ")
            elif str(prediction).lower() == "negative":
                st.error(f"**Market Sentiment: {str(prediction).upper()}** ")
            else:
                st.info(f"**Market Sentiment: {str(prediction).upper()}** ")

            if probs is not None:
                classes = [str(c).capitalize() for c in model.classes_]
                prob_df = pd.DataFrame(
                    {"Sentiment Class": classes, "Confidence Score": probs}
                ).sort_values(by="Confidence Score", ascending=False)

                st.write("**Class Probability Distribution:**")
                st.bar_chart(prob_df.set_index("Sentiment Class"))
                st.dataframe(
                    prob_df.style.format({"Confidence Score": "{:.2%}"}),
                    hide_index=True,
                    width="stretch",
                )
        except Exception as e:
            st.error(f"Prediction error: {e}")
