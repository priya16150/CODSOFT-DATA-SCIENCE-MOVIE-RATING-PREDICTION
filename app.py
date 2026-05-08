from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import joblib

app = Flask(__name__)

model = joblib.load('model.pkl')
label_encoders = joblib.load('label_encoders.pkl')

def safe_transform(encoder, value, default=0):
    try:
        return encoder.transform([value])[0]
    except:
        return default

def preprocess_input(data):
    year = int(data['year'])
    movie_age = 2026 - year
    is_old_movie = 1 if year < 2000 else 0
    
    num_actors = sum([
        data['actor1'] != 'Unknown',
        data['actor2'] != 'Unknown',
        data['actor3'] != 'Unknown'
    ])
    
    genre_encoded = safe_transform(label_encoders['Genre'], data['genre'])
    director_encoded = safe_transform(label_encoders['Director'], data['director'])
    actor1_encoded = safe_transform(label_encoders['Actor 1'], data['actor1'])
    actor2_encoded = safe_transform(label_encoders['Actor 2'], data['actor2'])
    actor3_encoded = safe_transform(label_encoders['Actor 3'], data['actor3'])
    
    director_avg_rating = 5.0
    actor1_avg_rating = 5.0
    
    features = pd.DataFrame([[
        year, data['duration'], data['votes'], movie_age, is_old_movie,
        num_actors, genre_encoded, director_encoded, actor1_encoded,
        actor2_encoded, actor3_encoded, director_avg_rating, actor1_avg_rating
    ]], columns=[
        'Year', 'Duration', 'Votes', 'movie_age', 'is_old_movie', 'num_actors',
        'genre_encoded', 'director_encoded', 'actor1_encoded', 'actor2_encoded',
        'actor3_encoded', 'director_avg_rating', 'actor1_avg_rating'
    ])
    return features

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = {
            'year': request.form['year'],
            'duration': float(request.form['duration']),
            'votes': float(request.form['votes']),
            'genre': request.form['genre'],
            'director': request.form['director'],
            'actor1': request.form['actor1'],
            'actor2': request.form['actor2'],
            'actor3': request.form['actor3']
        }
        features = preprocess_input(data)
        prediction = model.predict(features)[0]
        predicted_rating = round(prediction, 1)
        return render_template('index.html', prediction=predicted_rating)
    except Exception as e:
        return render_template('index.html', error=f"Error: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)