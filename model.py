import pandas as pd
import numpy as np
import re
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

def load_and_preprocess_data(filepath):
    """Load dataset and perform initial cleaning."""
    df = pd.read_csv(filepath, encoding='latin-1')
    
    df.columns = df.columns.str.strip()
    
    
    df = df.dropna(subset=['Rating'])
    
    df['Duration'] = df['Duration'].astype(str)
    df['Duration'] = df['Duration'].str.extract('(\d+)').astype(float)
    
    df['Year'] = df['Year'].astype(str).str.extract('(\d{4})').astype(float)
    
    df['Votes'] = df['Votes'].astype(str).str.replace(',', '')
    df['Votes'] = pd.to_numeric(df['Votes'], errors='coerce')
    
    df['Duration'].fillna(df['Duration'].median(), inplace=True)
    df['Votes'].fillna(df['Votes'].median(), inplace=True)
    df['Year'].fillna(df['Year'].median(), inplace=True)
    
    categorical_cols = ['Director', 'Actor 1', 'Actor 2', 'Actor 3', 'Genre']
    for col in categorical_cols:
        df[col] = df[col].fillna('Unknown')
    
    return df

def engineer_features(df):
    """Create new features for better prediction."""
    df['movie_age'] = 2026 - df['Year']
    
    df['is_old_movie'] = (df['Year'] < 2000).astype(int)
    
    actor_cols = ['Actor 1', 'Actor 2', 'Actor 3']
    df['num_actors'] = df[actor_cols].apply(lambda x: sum(x != 'Unknown'), axis=1)
    
    label_encoders = {}
    
    le_genre = LabelEncoder()
    df['genre_encoded'] = le_genre.fit_transform(df['Genre'])
    label_encoders['Genre'] = le_genre
    
    le_director = LabelEncoder()
    df['director_encoded'] = le_director.fit_transform(df['Director'])
    label_encoders['Director'] = le_director
    
    le_actor1 = LabelEncoder()
    df['actor1_encoded'] = le_actor1.fit_transform(df['Actor 1'])
    label_encoders['Actor 1'] = le_actor1
    
    le_actor2 = LabelEncoder()
    df['actor2_encoded'] = le_actor2.fit_transform(df['Actor 2'])
    label_encoders['Actor 2'] = le_actor2
    
    le_actor3 = LabelEncoder()
    df['actor3_encoded'] = le_actor3.fit_transform(df['Actor 3'])
    label_encoders['Actor 3'] = le_actor3
    
    director_avg_rating = df.groupby('Director')['Rating'].transform('mean')
    df['director_avg_rating'] = director_avg_rating
    
    actor1_avg_rating = df.groupby('Actor 1')['Rating'].transform('mean')
    df['actor1_avg_rating'] = actor1_avg_rating
    
    return df, label_encoders

def select_features(df):
    """Select features for model training."""
    feature_cols = [
        'Year', 'Duration', 'Votes', 'movie_age', 'is_old_movie', 'num_actors',
        'genre_encoded', 'director_encoded', 'actor1_encoded', 'actor2_encoded', 'actor3_encoded',
        'director_avg_rating', 'actor1_avg_rating'
    ]
    
    X = df[feature_cols]
    y = df['Rating']
    
    return X, y

def train_model(X_train, y_train):
    """Train Random Forest Regressor."""
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test):
    """Evaluate model and print metrics."""
    y_pred = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    print("Model Performance:")
    print(f"Mean Absolute Error (MAE): {mae:.4f}")
    print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
    print(f"R² Score: {r2:.4f}")
    
    return y_pred

def main():
    dataset_path = 'dataset/IMDb Movies India.csv'
    model_path = 'model.pkl'
    encoders_path = 'label_encoders.pkl'
    
    print("Loading and preprocessing data...")
    df = load_and_preprocess_data(dataset_path)
    
    print("Engineering features...")
    df, label_encoders = engineer_features(df)
    
    print("Selecting features...")
    X, y = select_features(df)
    
    print("Splitting data (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training Random Forest model...")
    model = train_model(X_train, y_train)
    
    print("Evaluating model...")
    y_pred = evaluate_model(model, X_test, y_test)
    
    joblib.dump(model, model_path)
    joblib.dump(label_encoders, encoders_path)
    
    print("\nModel and encoders saved successfully!")
    print(f"Model saved as '{model_path}'")
    print(f"Label encoders saved as '{encoders_path}'")
    
    return model, label_encoders, X, y

if __name__ == "__main__":
    main()