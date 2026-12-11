
import re
import numpy as np
import streamlit as st
import joblib

st.set_page_config(page_title="Arabic Sentiment Analysis", page_icon="💬")
st.title("Arabic Sentiment Analysis of Company Reviews")
st.write("Enter an Arabic company review to predict its sentiment.")

@st.cache_resource
def load_artifacts():
    vectorizer = joblib.load("tfidf_vectorizer.joblib")
    model = joblib.load("logistic_regression_tfidf.joblib")
    return vectorizer, model

def preprocess_arabic(text):
    text = re.sub(r"https?://\S+|www\\.\S+", " ", str(text))
    text = re.sub(r"@[\w_]+", " ", text)
    text = re.sub(r"[\u0617-\u061A\u064B-\u0652]", "", text)
    text = text.replace("ـ", "")
    text = re.sub(r"[إأآا]", "ا", text)
    text = text.replace("ى", "ي").replace("ؤ", "و").replace("ئ", "ي")
    text = re.sub(r"[^\u0600-\u06FF\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

vectorizer, model = load_artifacts()
review = st.text_area("اكتب مراجعتك هنا:", height=150,
                      placeholder="مثال: التطبيق ممتاز والخدمة سريعة")

if st.button("Analyze Sentiment", type="primary"):
    if not review.strip():
        st.warning("Please enter a review first.")
    else:
        cleaned = preprocess_arabic(review)
        features = vectorizer.transform([cleaned])
        prediction = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]
        confidence = float(np.max(probabilities))

        labels_ar = {
            "Positive": "إيجابي 😊| Positive",
            "Negative": "سلبي 🙁| Negative",
            "Neutral": "محايد 😐| Neutral "
        }
        st.subheader("Prediction")
        st.success(labels_ar.get(prediction, prediction))
        st.metric("Model confidence", f"{confidence:.1%}")

        class_index = list(model.classes_).index(prediction)
        names = np.array(vectorizer.get_feature_names_out())
        contributions = features.toarray()[0] * model.coef_[class_index]
        order = np.argsort(contributions)[::-1]
        terms = [(names[i], contributions[i]) for i in order
                 if contributions[i] > 0][:5]
        st.subheader("Important terms")
        if terms:
            st.write(", ".join(term for term, score in terms))
        else:
            st.write("No influential terms were identified for this review.")
        with st.expander("Show cleaned text"):
            st.write(cleaned)
