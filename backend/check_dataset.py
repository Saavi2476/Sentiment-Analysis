
# import pandas as pd

# data = pd.read_csv("sentiment_analysis_cleaned.csv")

# data = data[["text", "sentiment"]].dropna()

# # Display 20 random examples from each sentiment
# for sentiment in ["positive", "negative", "neutral"]:

#     print("\n" + "=" * 60)
#     print("SENTIMENT:", sentiment.upper())
#     print("=" * 60)

#     samples = data[data["sentiment"].str.lower() == sentiment]

#     print(samples.sample(
#         n=min(20, len(samples)),
#         random_state=42
#     ).to_string(index=False))

import pandas as pd

files = [
    "new_dataset/train_all.csv",
    "new_dataset/val_all.csv",
    "new_dataset/test_all.csv"
]

for file in files:
    df = pd.read_csv(file)

    print("\nFile:", file)
    print("Total rows:", len(df))
    print("Total null values:", df.isnull().sum().sum())
    print("Duplicate rows:", df.duplicated().sum())
    print("Duplicate sentences:", df["sentence"].duplicated().sum())