from flask import Flask, request, jsonify
import pickle
from preprocess import clean_text

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))
tfidf = pickle.load(open("tfidf.pkl", "rb"))

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    text = clean_text(data["complaint"])
    vec = tfidf.transform([text])
    pred = model.predict(vec)[0]
    return jsonify({"priority": pred})

if __name__ == "__main__":
    app.run(debug=True)
