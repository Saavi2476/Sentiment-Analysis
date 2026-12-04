import joblib

model = joblib.load("sentiment_model.pkl")

test_sentences = [
    "I love this, it is amazing and wonderful!",
    "I am very happy today.",
    "I hate this, it is terrible.",
    "This is the worst experience ever.",
    "Today I went to college.",
    "The meeting is scheduled for tomorrow."
]

for sentence in test_sentences:
    prediction = model.predict([sentence])[0]

    print("\nSentence:", sentence)
    print("Predicted sentiment:", prediction)