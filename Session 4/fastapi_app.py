import os

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

MODEL_VERSION = 'v1'
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'bike_price_v1.joblib')
FEATURES = ['age_years', 'km_driven', 'engine_cc', 'owner_count', 'brand_tier']

model = joblib.load(MODEL_PATH)
app = FastAPI(title='Ahmedabad Used Two-Wheeler Price API', version=MODEL_VERSION)


class BikeListing(BaseModel):
    """Input schema for a used two-wheeler listing."""

    age_years: int = Field(ge=0, le=30)
    km_driven: int = Field(ge=0)
    engine_cc: int = Field(ge=70, le=500)
    owner_count: int = Field(ge=1, le=5)
    brand_tier: int = Field(ge=1, le=3)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Return a uniform 422 payload listing every invalid or missing field."""
    fields = []
    for err in exc.errors():
        loc = err.get('loc', ())
        field_name = str(loc[-1]) if loc else 'body'
        if field_name not in fields:
            fields.append(field_name)

    return JSONResponse(
        status_code=422,
        content={'error': 'invalid_input', 'fields': fields},
    )


@app.get('/health')
def health():
    """Return service health status and loaded model version."""
    return {'status': 'ok', 'model_version': MODEL_VERSION}


@app.post('/predict')
def predict(listing: BikeListing):
    """Predict used two-wheeler price in INR for a validated listing."""
    row_df = pd.DataFrame(
        [{col: getattr(listing, col) for col in FEATURES}],
        columns=FEATURES,
    )
    pred_inr = int(round(float(model.predict(row_df)[0])))

    return {
        'predicted_price_inr': pred_inr,
        'model_version': MODEL_VERSION,
    }
