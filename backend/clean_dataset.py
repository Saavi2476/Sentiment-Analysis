
import pandas as pd

train = pd.read_csv("new_dataset/train_all.csv")
validation = pd.read_csv("new_dataset/val_all.csv")
test = pd.read_csv("new_dataset/test_all.csv")

# Remove exact duplicate rows
train = train.drop_duplicates()

# Remove sentences with conflicting labels
label_counts = train.groupby("sentence")["label"].nunique()
conflicting = label_counts[label_counts > 1].index

train = train[~train["sentence"].isin(conflicting)]

# Remove repeated sentences, keeping one copy
train = train.drop_duplicates(subset="sentence")

# Remove validation sentences already present in training
train_sentences = set(train["sentence"])
validation = validation[
    ~validation["sentence"].isin(train_sentences)
]

# Remove repeated validation sentences
validation = validation.drop_duplicates(subset="sentence")

# Remove test sentences already present in training or validation
known_sentences = set(train["sentence"]) | set(validation["sentence"])
test = test[~test["sentence"].isin(known_sentences)]

# Remove repeated test sentences
test = test.drop_duplicates(subset="sentence")

# Save cleaned files
train.to_csv("new_dataset/train_clean.csv", index=False)
validation.to_csv("new_dataset/val_clean.csv", index=False)
test.to_csv("new_dataset/test_clean.csv", index=False)

print("CLEANING COMPLETED!")
print("Training rows:", len(train))
print("Validation rows:", len(validation))
print("Testing rows:", len(test))

print("\nRemaining overlap:")
print("Train-validation:",
      len(set(train["sentence"]) & set(validation["sentence"])))
print("Train-test:",
      len(set(train["sentence"]) & set(test["sentence"])))
print("Validation-test:",
      len(set(validation["sentence"]) & set(test["sentence"])))
