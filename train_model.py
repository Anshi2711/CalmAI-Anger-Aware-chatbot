import joblib
import pandas as pd

from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report


# Load public Hugging Face emotion dataset
dataset = load_dataset("dair-ai/emotion")

label_names = dataset["train"].features["label"].names

print("Dataset labels:")
print(label_names)
print()

train_df = pd.DataFrame(dataset["train"])
test_df = pd.DataFrame(dataset["test"])

train_df["emotion"] = train_df["label"].apply(lambda x: label_names[x])
test_df["emotion"] = test_df["label"].apply(lambda x: label_names[x])

X_train = train_df["text"]
y_train = train_df["emotion"]

X_test = test_df["text"]
y_test = test_df["emotion"]

model = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        max_features=30000,
        stop_words=None
    )),
    ("classifier", LogisticRegression(
        max_iter=3000,
        class_weight="balanced",
        solver="liblinear"
    ))
])

print("Training CalmAI emotion model...")
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print()
print("Model accuracy:", accuracy_score(y_test, predictions))
print()
print(classification_report(y_test, predictions))

joblib.dump(model, "calmai_anger_model.pkl")

print()
print("Saved trained model as calmai_anger_model.pkl")


# Quick testing
test_messages = [
    "I am so angry right now",
    "I cannot calm down",
    "This is making me furious",
    "I feel sad and tired",
    "I feel happy today",
    "I just want to sleep",
    "I don't want to talk about it",
    "You are giving me nonsense answers"
]

print()
print("Quick test predictions:")

for message in test_messages:
    prediction = model.predict([message])[0]
    confidence = max(model.predict_proba([message])[0])
    print(f"{message} => {prediction} ({confidence:.2f})")