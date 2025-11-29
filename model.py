import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from preprocess import clean_text
import pickle

data = pd.read_csv("sample_data.csv")
data["clean"] = data["complaint"].apply(clean_text)

tfidf = TfidfVectorizer()
X = tfidf.fit_transform(data["clean"])
y = data["priority"]

model = MultinomialNB()
model.fit(X, y)

pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(tfidf, open("tfidf.pkl", "wb"))
