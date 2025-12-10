from pydantic import BaseModel

class RecommendationRequest(BaseModel):
    user_id: int
    n: int = 5