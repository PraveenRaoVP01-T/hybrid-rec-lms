from fastapi import FastAPI
from app.models import train_model, get_recommendations
from app.utils import load_data, preprocess
from app.schemas import RecommendationRequest  # Define in schemas.py: e.g., class RecommendationRequest(BaseModel): user_id: int; n: int = 5
import joblib 
import pandas as pd

app = FastAPI(title="Hybrid LMS Recommender POC")

@app.post("/train")
def train():
    interactions, courses = load_data()
    dataset, interactions_matrix, item_features = preprocess(interactions, courses)
    model = train_model(interactions_matrix, item_features)
    return {"status": "Model trained and saved"}

@app.get("/recommend/{user_id}")
def recommend(user_id: int, n: int = 5):
    # Load pre-trained model for inference
    model = joblib.load('models/hybrid_model.pkl')
    interactions, courses = load_data()
    dataset, interactions_matrix, _ = preprocess(interactions, pd.DataFrame(courses))  # Minimal for mapping
    recs = get_recommendations(model, dataset, user_id, interactions_matrix, interactions, courses,n)
    return {"user_id": user_id, "recommendations": recs}