import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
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

model = LogisticRegression(
    C = 75,
    max_iter = 1000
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

print("Classification report: ")
print(classification_report(y_test, predictions))