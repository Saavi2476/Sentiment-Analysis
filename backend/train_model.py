
# # import pandas as pd
# # import joblib

# # from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
# # from sklearn.pipeline import Pipeline
# # from sklearn.feature_extraction.text import TfidfVectorizer
# # from sklearn.linear_model import LogisticRegression
# # from sklearn.svm import LinearSVC
# # from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# # # Load dataset
# # data = pd.read_csv("sentiment_analysis_cleaned.csv")

# # # Clean required columns
# # data = data[["text", "sentiment"]].dropna()
# # data = data.drop_duplicates()

# # data["text"] = data["text"].astype(str).str.strip()
# # data["sentiment"] = data["sentiment"].astype(str).str.strip().str.lower()

# # data = data[data["text"] != ""]

# # X = data["text"]
# # y = data["sentiment"]

# # print("Dataset records:", len(data))
# # print("\nSentiment distribution:")
# # print(y.value_counts())

# # # Split data
# # X_train, X_test, y_train, y_test = train_test_split(
# #     X, y,
# #     test_size=0.20,
# #     random_state=42,
# #     stratify=y
# # )

# # # Create pipeline
# # pipeline = Pipeline([
# #     ("tfidf", TfidfVectorizer(
# #         sublinear_tf=True,
# #         max_features=10000
# #     )),
# #     ("classifier", LogisticRegression(max_iter=2000))
# # ])

# # # Compare algorithms and parameters
# # parameter_grid = [
# #     {
# #         "tfidf__ngram_range": [(1, 1), (1, 2)],
# #         "tfidf__min_df": [1, 2],
# #         "classifier": [
# #             LogisticRegression(
# #                 max_iter=2000,
# #                 class_weight="balanced"
# #             )
# #         ],
# #         "classifier__C": [0.5, 1, 2]
# #     },
# #     {
# #         "tfidf__ngram_range": [(1, 1), (1, 2)],
# #         "tfidf__min_df": [1, 2],
# #         "classifier": [
# #             LinearSVC(class_weight="balanced")
# #         ],
# #         "classifier__C": [0.5, 1, 2]
# #     }
# # ]

# # # Five-fold cross-validation
# # cv = StratifiedKFold(
# #     n_splits=5,
# #     shuffle=True,
# #     random_state=42
# # )

# # search = GridSearchCV(
# #     pipeline,
# #     parameter_grid,
# #     cv=cv,
# #     scoring="f1_macro",
# #     n_jobs=-1
# # )

# # print("\nComparing machine learning models...")
# # search.fit(X_train, y_train)

# # # Select best model
# # best_model = search.best_estimator_

# # print("\nBest parameters:")
# # print(search.best_params_)

# # print("\nBest cross-validation F1-score:")
# # print(round(search.best_score_ * 100, 2), "%")

# # # Evaluate on test data
# # predictions = best_model.predict(X_test)

# # print("\nTest accuracy:")
# # print(round(accuracy_score(y_test, predictions) * 100, 2), "%")

# # print("\nClassification report:")
# # print(classification_report(y_test, predictions))

# # print("\nConfusion matrix:")
# # print(confusion_matrix(y_test, predictions, labels=best_model.classes_))
# # print("Class order:", best_model.classes_)

# # # Save selected model
# # joblib.dump(best_model, "sentiment_model.pkl")

# # print("\nBest model saved successfully!")



# import pandas as pd
# import joblib

# from sklearn.pipeline import Pipeline
# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.linear_model import LogisticRegression
# from sklearn.svm import LinearSVC
# from sklearn.metrics import accuracy_score, f1_score, classification_report

# # Load cleaned datasets
# train = pd.read_csv("new_dataset/train_clean.csv")
# validation = pd.read_csv("new_dataset/val_clean.csv")
# test = pd.read_csv("new_dataset/test_clean.csv")

# X_train = train["sentence"].astype(str)
# y_train = train["label"]

# X_val = validation["sentence"].astype(str)
# y_val = validation["label"]

# X_test = test["sentence"].astype(str)
# y_test = test["label"]

# # Define two machine learning models
# models = {
#     "Logistic Regression": LogisticRegression(
#         max_iter=1000,
#         class_weight="balanced"
#     ),

#     "Linear SVC": LinearSVC(
#         class_weight="balanced"
#     )
# }

# best_model = None
# best_score = -1
# best_name = ""

# # Train and compare models
# for name, algorithm in models.items():

#     pipeline = Pipeline([
#         ("tfidf", TfidfVectorizer(
#             ngram_range=(1, 2),
#             min_df=2,
#             max_features=50000,
#             sublinear_tf=True
#         )),
#         ("classifier", algorithm)
#     ])

#     print("\nTraining:", name)

#     pipeline.fit(X_train, y_train)

#     predictions = pipeline.predict(X_val)

#     accuracy = accuracy_score(y_val, predictions)
#     f1 = f1_score(y_val, predictions, average="macro")

#     print("Validation Accuracy:", round(accuracy * 100, 2), "%")
#     print("Validation Macro F1:", round(f1 * 100, 2), "%")

#     if f1 > best_score:
#         best_score = f1
#         best_model = pipeline
#         best_name = name

# # Evaluate the selected model on test data
# print("\nBest Model:", best_name)

# test_predictions = best_model.predict(X_test)

# print("\nFINAL TEST RESULTS")
# print("Test Accuracy:",
#       round(accuracy_score(y_test, test_predictions) * 100, 2), "%")

# print("Test Macro F1:",
#       round(f1_score(y_test, test_predictions, average="macro") * 100, 2), "%")

# print("\nClassification Report:")
# print(classification_report(y_test, test_predictions))

# # Save selected model
# joblib.dump(best_model, "sentiment_model.pkl")

# print("\nModel saved successfully as sentiment_model.pkl")





# Set memory/thread limits BEFORE importing ML libraries
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import pandas as pd
import numpy as np
import joblib

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, classification_report

print("Loading datasets...")

train = pd.read_csv("new_dataset/train_clean.csv")
validation = pd.read_csv("new_dataset/val_clean.csv")
test = pd.read_csv("new_dataset/test_clean.csv")

X_train = train["sentence"].astype(str)
y_train = train["label"]

X_val = validation["sentence"].astype(str)
y_val = validation["label"]

X_test = test["sentence"].astype(str)
y_test = test["label"]

print("Datasets loaded!")
print("Training samples:", len(X_train))

# Use a lightweight TF-IDF + LinearSVC model
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 1),
        min_df=3,
        max_features=10000,
        sublinear_tf=True,
        dtype=np.float32
    )),
    ("classifier", LinearSVC(
        class_weight="balanced",
        max_iter=2000
    ))
])

print("\nTraining LinearSVC model...")
model.fit(X_train, y_train)

print("Training completed!")

# Validation evaluation
val_predictions = model.predict(X_val)

print("\nVALIDATION RESULTS")
print("Accuracy:",
      round(accuracy_score(y_val, val_predictions) * 100, 2), "%")
print("Macro F1:",
      round(f1_score(y_val, val_predictions, average="macro") * 100, 2), "%")

# Final test evaluation
test_predictions = model.predict(X_test)

print("\nFINAL TEST RESULTS")
print("Accuracy:",
      round(accuracy_score(y_test, test_predictions) * 100, 2), "%")
print("Macro F1:",
      round(f1_score(y_test, test_predictions, average="macro") * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, test_predictions))

# Save model
joblib.dump(model, "sentiment_model.pkl")

print("\nModel saved successfully!")
