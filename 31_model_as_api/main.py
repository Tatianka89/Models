import dill
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

with open('model/loan_pipe.pkl', 'rb') as file:
    model_data = dill.load(file)

model = model_data['model']
metadata = model_data['metadata']


class Form(BaseModel):
    Loan_ID: str
    Gender: str
    Married: str
    Dependents: str
    Education: str
    Self_Employed: str
    ApplicantIncome: float
    CoapplicantIncome: float
    LoanAmount: float
    Loan_Amount_Term: float
    Credit_History: int
    Property_Area: str


class Prediction(BaseModel):
    Loan_ID: str
    Result: float


@app.get('/status')
def status():
    return "I'm OK"


@app.get('/version')
def version():
    return metadata


@app.post('/predict', response_model=Prediction)
def predict(form: Form):
    df = pd.DataFrame([form.dict()]).drop('Loan_ID', axis=1)
    y = model.predict(df)
    return {'Loan_ID': form.Loan_ID, 'Result': float(y[0])}
