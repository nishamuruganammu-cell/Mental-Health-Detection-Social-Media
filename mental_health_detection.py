# Early Detection of Mental Health Issues Using Social Media Posts
# Author: Your Name

import pandas as pd
import numpy as np
import re

from textblob import TextBlob

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# -----------------------------
# 1. Load Dataset
# -----------------------------

data = pd.read_csv("Combined Data.csv")

print("Dataset loaded successfully")
print(data.head())


# -----------------------------
# 2. Text Preprocessing
# -----------------------------

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub("[^a-zA-Z]", " ", text)
    text = text.strip()
    return text

data["clean_text"] = data["statement"].apply(clean_text)


# -----------------------------
# 3. Sentiment Analysis
# -----------------------------

data["sentiment_score"] = data["clean_text"].apply(
    lambda x: TextBlob(x).sentiment.polarity
)


# -----------------------------
# 4. Linguistic Features
# -----------------------------

data["word_count"] = data["clean_text"].apply(lambda x: len(x.split()))

data["negative_word_count"] = data["clean_text"].apply(
    lambda x: x.count("sad") +
              x.count("anxious") +
              x.count("depressed") +
              x.count("lonely") +
              x.count("stress")
)


# -----------------------------
# 5. Behavioral Features
# -----------------------------

data["post_length"] = data["clean_text"].apply(len)

data["exclamation_count"] = data["statement"].apply(lambda x: str(x).count("!"))


# -----------------------------
# 6. TF-IDF Text Vectorization
# -----------------------------

vectorizer = TfidfVectorizer(max_features=1000)

X_text = vectorizer.fit_transform(data["clean_text"]).toarray()


# -----------------------------
# 7. Combine Features
# -----------------------------

extra_features = data[[
    "sentiment_score",
    "word_count",
    "negative_word_count",
    "post_length",
    "exclamation_count"
]].values

X = np.concatenate([X_text, extra_features], axis=1)

y = data["status"]


# -----------------------------
# 8. Train/Test Split
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# -----------------------------
# 9. Train Machine Learning Model
# -----------------------------

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)


# -----------------------------
# 10. Prediction
# -----------------------------

predictions = model.predict(X_test)


# -----------------------------
# 11. Accuracy Calculation
# -----------------------------

accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", accuracy)
