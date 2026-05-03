from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from contextlib import asynccontextmanager
from src.predict import load_artifacts, predict_category

# ── Lifespan: load model once at startup ────────────────────────────────────
ml_models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load ML artifacts once when API starts.
    Keeps model in memory for all subsequent requests.
    """
    print("Loading ML artifacts...")
    ml_models["model"], ml_models["vectorizer"], ml_models["le"] = load_artifacts()
    print("✅ Model loaded successfully.")
    yield
    ml_models.clear()


# ── App initialisation ───────────────────────────────────────────────────────
app = FastAPI(
    title="Mental Health Triage API",
    description="""
    A REST API that classifies mental health statements into categories:
    Normal, Depression, Anxiety, Bipolar, Stress, Personality Disorder, Suicidal.
    """,
    version="1.0.0",
    lifespan=lifespan
)


# ── Request / Response schemas ───────────────────────────────────────────────
class PredictRequest(BaseModel):
    text: str

    class Config:
        json_schema_extra = {
            "example": {
                "text": "I have been feeling completely hopeless and empty for weeks now."
            }
        }


class PredictResponse(BaseModel):
    prediction: str
    confidence: float | None
    all_scores: dict


# ── Routes ───────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    """Root endpoint — confirms API is running."""
    return {
        "message": "Mental Health Triage API is running.",
        "docs":    "/docs",
        "health":  "/health"
    }


@app.get("/health")
def health():
    """Health check endpoint — confirms model is loaded."""
    if not ml_models:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    return {
        "status": "healthy",
        "model_loaded": True
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    """
    Accepts a mental health statement and returns:
    - predicted category
    - confidence score
    - probability scores for all categories
    """
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Input text cannot be empty.")

    try:
        result = predict_category(
            text=request.text,
            model=ml_models["model"],
            vectorizer=ml_models["vectorizer"],
            le=ml_models["le"]
        )
        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))