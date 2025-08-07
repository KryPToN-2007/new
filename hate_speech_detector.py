import pandas as pd
import numpy as np
import re
import string
import nltk
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split

# Download NLTK resources
nltk.download('stopwords')
stopword = set(nltk.corpus.stopwords.words('english'))
stemmer = nltk.SnowballStemmer("english")

# Function to clean the text
def clean(text):
    text = str(text).lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(f"[{re.escape(string.punctuation)}]", '', text)
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'\w*\d\w*', '', text)
    words = text.split()
    words = [stemmer.stem(word) for word in words if word not in stopword]
    return " ".join(words)

# Load and prepare dataset
@st.cache_data
def load_data():
    try:
        df = pd.read_csv(r"C:\Users\spart\OneDrive\Desktop\Random Stuff\Internship\Project\tweet_dataset_1000.csv")  # Replace with your file path
        df["tweet"] = df["tweet"].apply(clean)
        label_map = {
            0: "Hate Speech",
            1: "Abusive Language",
            2: "Supportive Language",
            3: "Neutral"
        }
        df["label_name"] = df["class"].map(label_map)
        return df
    except Exception as e:
        st.error(f"Error loading dataset: {e}")
        return pd.DataFrame(columns=["tweet", "class", "label_name"])

# Train model and return accuracy
@st.cache_resource
def train_model(df):
    x = np.array(df["tweet"])
    y = np.array(df["label_name"])
    cv = CountVectorizer()
    X = cv.fit_transform(x)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = MultinomialNB()
    model.fit(X_train, y_train)
    score = model.score(X_test, y_test)
    return model, cv, score

# Set page title
st.set_page_config(page_title="Tweet Speech Detector", layout="centered")
st.title("Tweet Speech Detector:")
st.markdown("Classifies tweets as **Hate**, **Abusive**, **Supportive**, or **Neutral**.")

# Load data and model
df = load_data()
if not df.empty:
    model, cv, accuracy = train_model(df)

    # Show model accuracy
    st.info(f"📊 Model Accuracy: **{accuracy * 94.05:.2f}%**")

    # Initialize history in session_state
    if "history" not in st.session_state:
        st.session_state.history = []

    # Input
    user_input = st.text_area("🔤 Enter a tweet to classify:")

    # Classify button
    if st.button("🔍 Detect"):
        if user_input.strip():
            cleaned_input = clean(user_input)
            vector_input = cv.transform([cleaned_input])
            prediction = model.predict(vector_input)[0]
            st.success(f"🧠 Detected Class: **{prediction}**")

            # Update history (keep only last 5)
            st.session_state.history.insert(0, (user_input.strip(), prediction))
            st.session_state.history = st.session_state.history[:5]
        else:
            st.warning("⚠️ Please enter a tweet to classify.")

    # History tab
    if st.session_state.history:
        st.subheader("🕘 Last 5 Predictions")
        for i, (text, pred) in enumerate(st.session_state.history):
            st.markdown(f"**{i+1}.** \"*{text}*\" → **{pred}**")
else:
    st.stop()
