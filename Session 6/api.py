from fastapi import FastAPI
from pydantic import BaseModel, Field

from scoring import score_application

app = FastAPI(title='Sabarmati FinServe Loan Risk API', version='1.0.0')


class LoanApplication(BaseModel):
    """Pydantic schema validating loan application inputs."""

    monthly_income_inr: float = Field(gt=0)
    loan_amount_inr: float = Field(gt=0)
    tenure_months: int = Field(ge=1, le=360)
    credit_score: int = Field(ge=300, le=900)
    existing_emi_inr: float = Field(ge=0)


@app.post('/score')
def score(application: LoanApplication):
    """Score a validated loan application and return probability and decision."""
    return score_application(application.model_dump())
