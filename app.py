
from flask import Flask, render_template, request
import pickle
import string

app = Flask(__name__)

with open('fake_job_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('tfidf_vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        job_text = request.form['job_text']
        cleaned = clean_text(job_text)
        vect_text = vectorizer.transform([cleaned])
        prediction = model.predict(vect_text)[0]
        result = 'Fake Job Post' if prediction == 1 else 'Real Job Post'
        return render_template('result.html', prediction=result)

if __name__ == '__main__':
    app.run(debug=True)
