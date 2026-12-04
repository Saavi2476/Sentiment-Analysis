import pandas as pd

train = pd.read_csv("new_dataset/train_all.csv")
validation = pd.read_csv("new_dataset/val_all.csv")
test = pd.read_csv("new_dataset/test_all.csv")

print("TRAIN DUPLICATE SENTENCES:")
print(train[train.duplicated("sentence", keep=False)]
      [["sentence", "label"]].sort_values("sentence").to_string(index=False))

print("\nVALIDATION DUPLICATE SENTENCES:")
print(validation[validation.duplicated("sentence", keep=False)]
      [["sentence", "label"]].to_string(index=False))

print("\nTRAIN-VALIDATION OVERLAP:")
print(len(set(train["sentence"]) & set(validation["sentence"])))

print("\nTRAIN-TEST OVERLAP:")
print(len(set(train["sentence"]) & set(test["sentence"])))

print("\nVALIDATION-TEST OVERLAP:")
print(len(set(validation["sentence"]) & set(test["sentence"])))