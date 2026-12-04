
import pandas as pd

train = pd.read_csv("new_dataset/train_all.csv")
validation = pd.read_csv("new_dataset/val_all.csv")
test = pd.read_csv("new_dataset/test_all.csv")

print("TRAIN DATA:", train.shape)
print("VALIDATION DATA:", validation.shape)
print("TEST DATA:", test.shape)

print("\nAvailable columns:")
print(train.columns.tolist())

print("\nSentiment distribution:")
print(train["label"].value_counts())

print("\nSample records:")
print(train[["sentence", "label"]].head())
