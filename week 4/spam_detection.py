"""SMS Spam Detection with TF-IDF and Naive Bayes.
Keep spam.csv in the same folder as this script."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

HERE = Path(__file__).parent

# 1. Load the dataset (the file is not UTF-8, so latin-1 is needed)
df = pd.read_csv(HERE / "spam.csv", encoding="latin-1")[["v1", "v2"]]
df.columns = ["label", "message"]

# 2. Explore the columns
print(df.head())
print("\nShape:", df.shape)
print("\nMissing values:\n", df.isnull().sum())
print("\nLabel counts:\n", df["label"].value_counts())
df["length"] = df["message"].str.len()
print("\nAverage message length:\n", df.groupby("label")["length"].mean())
print("\nDuplicate rows:", df.duplicated(["label", "message"]).sum())
df = df.drop_duplicates(["label", "message"])   # so test messages aren't seen in training

# 4. Split first, so TF-IDF learns only from the training data
X_train, X_test, y_train, y_test = train_test_split(
    df["message"], df["label"], test_size=0.2, random_state=42, stratify=df["label"])

# 3. Convert text into TF-IDF features
tfidf = TfidfVectorizer(stop_words="english")
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)
print("\nTrain features:", X_train_tfidf.shape, " Test features:", X_test_tfidf.shape)

# 5. Train Naive Bayes (alpha=0.1 is lighter smoothing than the default 1.0,
#    which misses much more spam on this data)
model = MultinomialNB(alpha=0.1)
model.fit(X_train_tfidf, y_train)

# 6. Predict
y_pred = model.predict(X_test_tfidf)

# 7. Evaluate (spam is the positive class)
print(f"\nAccuracy : {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred, pos_label='spam'):.4f}")
print(f"Recall   : {recall_score(y_test, y_pred, pos_label='spam'):.4f}")
print("\n", classification_report(y_test, y_pred))
cm = confusion_matrix(y_test, y_pred, labels=["ham", "spam"])
print("Confusion matrix [rows = actual, columns = predicted; ham, spam]:\n", cm)

# Try your own messages
samples = ["Congratulations! You won a free prize. Call now to claim.",
           "Are we still meeting for lunch tomorrow?"]
for msg, label in zip(samples, model.predict(tfidf.transform(samples))):
    print(f"{label.upper():4} -> {msg}")

ConfusionMatrixDisplay(cm, display_labels=["ham", "spam"]).plot(cmap="Blues")
plt.title("Spam Detection - Confusion Matrix")
plt.savefig(HERE / "confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.show()
