# Project Goal:
# This project builds a binary sentiment classification model that
# predicts whether a movie review is positive or negative.
#
# Dataset:
# The dataset contains 50,000 movie reviews with two columns:
#   1. review     - the text of the movie review
#   2. sentiment  - the label, either "positive" or "negative"
#
# The target column was converted into numeric form:
#   positive -> 1
#   negative -> 0
#
# The dataset is perfectly balanced, with:
#   25,000 positive reviews
#   25,000 negative reviews
#
# Several models and vectorizer settings were tested, including:
#   - CountVectorizer with Logistic Regression
#   - TF-IDF with Logistic Regression
#   - Tuned Logistic Regression
#   - LinearSVC
#   - Tuned LinearSVC
#   - Character n-grams
#   - Combined word and character features
#
# Best Model:
# The best performing classic machine learning model was:
#
#   TfidfVectorizer(ngram_range=(1, 2))
#   LinearSVC(C=10)
#
# Final Performance:
#   Accuracy: 92.17%
#
# Confusion Matrix:
#   [[4572, 428],  [[TN, FP],
#    [ 355, 4645]]  [FN, TP]]
#
# Limitations:
# The model still struggles with reviews involving sarcasm, mixed
# opinions, "so bad it's good" statements, and reviews where the final
# opinion appears only near the end.

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

df = pd.read_csv("reviews_dataset.csv")
df["sentiment_num"] = df["sentiment"].map({
    "positive" : 1,
    "negative" : 0
})

x = df["review"]
y = df["sentiment_num"]

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size = 0.2,
    random_state = 42,
    stratify = y
)

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2)
    )

x_train_vectorized = vectorizer.fit_transform(x_train)
x_test_vectorized = vectorizer.transform(x_test)

model = LinearSVC(
    C = 10
)

model.fit(x_train_vectorized, y_train)

predictions = model.predict(x_test_vectorized)

accuracy = accuracy_score(y_test, predictions)

print("Accuracy: ")
print(accuracy)
print()

cm = confusion_matrix(y_test, predictions)

print("Confusion matrix:")
print(cm)
print()

print(classification_report(y_test, predictions))