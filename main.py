"""Sentiment Analysis NLP - portfolio project by Kuruva Siva.
TF-IDF + Logistic Regression on sample reviews. Metrics print at runtime.
Run: pip install scikit-learn && python main.py
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report

REVIEWS = [
    ("I love this product, excellent quality and fast delivery", "positive"),
    ("Amazing experience, very happy and satisfied", "positive"),
    ("Great service, friendly support and wonderful value", "positive"),
    ("Fantastic app, easy to use and highly recommended", "positive"),
    ("Best purchase ever, superb performance and design", "positive"),
    ("Terrible quality, very disappointed and frustrated", "negative"),
    ("Worst service, rude support and slow delivery", "negative"),
    ("I hate this app, it crashes and wastes my time", "negative"),
    ("Poor product, broken item and bad experience", "negative"),
    ("Awful quality, unhappy customer, never again", "negative"),
] * 4  # repeat sample so a train/test split is possible

texts, labels = zip(*REVIEWS)
X_train, X_test, y_train, y_test = train_test_split(texts, labels, test_size=0.25, random_state=42, stratify=labels)
model = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
                  ("clf", LogisticRegression(max_iter=1000))])
model.fit(X_train, y_train)
print(classification_report(y_test, model.predict(X_test)))

for sentence in ["This is a wonderful and excellent product", "Bad quality and terrible support"]:
    proba = model.predict_proba([sentence])[0]
    print(sentence, "->", model.predict([sentence])[0], dict(zip(model.classes_, proba.round(3))))
