# Task 1

import pandas as pd
import re
import nltk
import matplotlib.pyplot as plt
from collections import Counter
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.util import bigrams

nltk.download('punkt')
nltk.download('stopwords')

data = {
    "review": [
        "The product is really good and high quality",
        "I love this product, very useful and easy to use",
        "Bad quality, I am not satisfied",
        "Excellent product, works perfectly",
        "Not good, poor experience",
        "Amazing quality and fast delivery",
        "Very bad product, waste of money",
        "I am happy with this purchase",
        "Quality is okay but could be better",
        "Best product I have ever used",
        "Terrible experience, not recommended",
        "Good value for money",
        "Superb quality and performance",
        "Not satisfied with the product",
        "Works well, good quality"
    ]
}

df = pd.DataFrame(data)

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text

df["clean"] = df["review"].apply(clean_text)

print(len(df))
print(df["clean"].apply(lambda x: len(x.split())).mean())


# Task 2

stop_words = set(stopwords.words('english'))

tokens_before = []
tokens_after = []

for text in df["clean"]:
    tokens = word_tokenize(text)
    tokens_before.extend(tokens)

    filtered = [t for t in tokens if t not in stop_words and len(t) > 2]
    tokens_after.extend(filtered)

print(len(tokens_before))
print(len(tokens_after))


# Task 3

counter = Counter(tokens_after)

most_common = counter.most_common(15)

words, counts = zip(*most_common)

plt.figure(figsize=(10,6))
plt.barh(words, counts)
plt.xlabel("Frequency")
plt.title("Top 15 Frequent Words")
plt.gca().invert_yaxis()

plt.savefig("feedback_word_freq.png")
plt.show()


# Task 4

all_bigrams = list(bigrams(tokens_after))
bigram_counter = Counter(all_bigrams)

top_bigrams = bigram_counter.most_common(10)

bigram_df = pd.DataFrame(
    [(" ".join(k), v) for k, v in top_bigrams],
    columns=["Bigram", "Frequency"]
)

print(bigram_df)

bigram_df.to_csv("feedback_bigrams.csv", index=False)