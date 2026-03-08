from sklearn.datasets import fetch_20newsgroups
import pandas as pd
import os
import re

print("Starting dataset download...")

os.makedirs("data", exist_ok=True)

print("Downloading 20 Newsgroups dataset...")

dataset = fetch_20newsgroups(
    subset="all",
    remove=("headers", "footers", "quotes")
)

print("Dataset downloaded successfully!")

documents = dataset.data
labels = dataset.target
categories = dataset.target_names

print("Total documents:", len(documents))
print("Total categories:", len(categories))


"""
Text Cleaning Function

We clean the text to improve embedding quality.

Steps:
1. Convert text to lowercase
2. Remove special characters
3. Remove numbers
4. Remove extra spaces

Reason:
Embedding models work better when noise like symbols
and irregular formatting is removed.
"""

def clean_text(text):

    text = text.lower()

    text = re.sub(r"[^a-zA-Z\s]", " ", text)

    text = re.sub(r"\s+", " ", text).strip()

    return text


print("Cleaning documents...")

cleaned_docs = [clean_text(doc) for doc in documents]

print("Creating dataframe...")

df = pd.DataFrame({
    "text": cleaned_docs,
    "label": labels
})

print("Saving dataset...")

df.to_csv("data/newsgroups_cleaned.csv", index=False)

print("Cleaned dataset saved to data/newsgroups_cleaned.csv")