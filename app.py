from pathlib import Path
import pickle
from typing import Dict

import pandas as pd
import torch
import torch.nn as nn
from fastapi import FastAPI, Form, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from starlette.requests import Request


BASE_DIR = Path(__file__).resolve().parent
ENCODERS_PATH = BASE_DIR / "encoders.pkl"
MODEL_PATH = BASE_DIR / "SocialMediaAffectClassifier.pth"
DATA_PATH = BASE_DIR / "Social_media_impact_on_life.csv"


class Classifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear_layer_stack = nn.Sequential(
            nn.Linear(13, 16),
            nn.ReLU(),
            nn.Linear(16, 16),
            nn.ReLU(),
            nn.Linear(16, 16),
            nn.ReLU(),
            nn.Linear(16, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_layer_stack(x)


with open(ENCODERS_PATH, "rb") as f:
    encoder_bundle: Dict[str, object] = pickle.load(f)

transformer = encoder_bundle["transformer"]
y_encoder = encoder_bundle["y_encoder"]
columns = encoder_bundle["columns"]

model = Classifier()
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()

raw_df = pd.read_csv(DATA_PATH)
country_counts = raw_df["Country"].value_counts()
country_options = sorted(country_counts[country_counts > 1].index.tolist() + ["Other"])
platform_ratio = raw_df["Most_Used_Platform"].value_counts(normalize=True) * 100
kept_platforms = platform_ratio[platform_ratio > 1].index.tolist()
platform_options = sorted(kept_platforms)

templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))
app = FastAPI(title="Social Media Impact Predictor")


class PredictionInput(BaseModel):
    age: float = Field(..., alias="Age")
    gender: str = Field(..., alias="Gender")
    academic_level: str = Field(..., alias="Academic_Level")
    country: str = Field(..., alias="Country")
    avg_daily_usage_hours: float = Field(..., alias="Avg_Daily_Usage_Hours")
    most_used_platform: str = Field(..., alias="Most_Used_Platform")
    affects_academic_performance: str = Field(..., alias="Affects_Academic_Performance")
    sleep_hours_per_night: float = Field(..., alias="Sleep_Hours_Per_Night")
    mental_health_score: float = Field(..., alias="Mental_Health_Score")

    model_config = {"populate_by_name": True}


def _predict(input_data: dict) -> dict:
    frame = pd.DataFrame([input_data], columns=columns)
    try:
        encoded = transformer.transform(frame)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Encoding error: {exc}") from exc

    tensor_input = torch.tensor(encoded, dtype=torch.float32)
    with torch.inference_mode():
        logits = model(tensor_input)
        probs = torch.softmax(logits, dim=1).numpy()[0]
        class_idx = int(torch.argmax(logits, dim=1).item())

    label = y_encoder.inverse_transform([[class_idx]])[0][0]
    return {
        "prediction": label,
        "prediction_index": class_idx,
        "probabilities": {
            "Negative": float(probs[0]),
            "Neutral": float(probs[1]),
            "Positive": float(probs[2]),
        },
    }


@app.get("/", response_class=HTMLResponse)
def home(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "request": request,
            "result": None,
            "error": None,
            "form_data": {},
            "country_options": country_options,
            "platform_options": platform_options,
        },
    )


@app.post("/predict")
def predict(payload: PredictionInput) -> dict:
    return _predict(payload.model_dump(by_alias=True))


@app.post("/predict-form", response_class=HTMLResponse)
def predict_form(
    request: Request,
    age: float = Form(...),
    gender: str = Form(...),
    academic_level: str = Form(...),
    country: str = Form(...),
    avg_daily_usage_hours: float = Form(...),
    most_used_platform: str = Form(...),
    affects_academic_performance: str = Form(...),
    sleep_hours_per_night: float = Form(...),
    mental_health_score: float = Form(...),
) -> HTMLResponse:
    form_data = {
        "age": age,
        "gender": gender,
        "academic_level": academic_level,
        "country": country,
        "avg_daily_usage_hours": avg_daily_usage_hours,
        "most_used_platform": most_used_platform,
        "affects_academic_performance": affects_academic_performance,
        "sleep_hours_per_night": sleep_hours_per_night,
        "mental_health_score": mental_health_score,
    }

    model_input = {
        "Age": age,
        "Gender": gender,
        "Academic_Level": academic_level,
        "Country": country,
        "Avg_Daily_Usage_Hours": avg_daily_usage_hours,
        "Most_Used_Platform": most_used_platform,
        "Affects_Academic_Performance": affects_academic_performance,
        "Sleep_Hours_Per_Night": sleep_hours_per_night,
        "Mental_Health_Score": mental_health_score,
    }

    try:
        result = _predict(model_input)
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "request": request,
                "result": result,
                "error": None,
                "form_data": form_data,
                "country_options": country_options,
                "platform_options": platform_options,
            },
        )
    except HTTPException as exc:
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "request": request,
                "result": None,
                "error": exc.detail,
                "form_data": form_data,
                "country_options": country_options,
                "platform_options": platform_options,
            },
        )
