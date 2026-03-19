from fastapi import FastAPI,Depends
from fastapi.middleware.cors import CORSMiddleware
import joblib
import numpy as np
from pydantic import BaseModel
import pandas as pd
from database import SessionLocal, TriageLog
from sqlalchemy.orm import Session
from sqlalchemy import func

app = FastAPI(title = "mlops_triage")

app.add_middleware(
    CORSMiddleware,
    allow_methods =  ["*"],
    allow_headers= ["*"] ,
    allow_credentials = True,
    allow_origins =  ["*"]
)

print("[SYSTEM-LOG] Loading Triage AI Model...")
model = joblib.load("triage_model_v1.pkl")
print("[SYSTEM-LOG] Model successfully loaded.")

class PatientSysmptoms(BaseModel):
    pain_level: float
    heart_rate: float
    age: int
    temperature:float

class Correctedlog(BaseModel):
    log_id: int
    corrected_priority: int


class SystemMetrics(BaseModel):
    Status: str
    System_Health: str
    Total_Predictions_Made: float
    total_corrections: float
    error_rate: str



    


PRIORITY_MAP = {0: "Routine", 1: "Urgent", 2: "Critical"}



def get_db():
    try:
        db = SessionLocal()
        yield db
    finally:
        db.close()




model = joblib.load("triage_model_v1.pkl")

@app.post("/predict_patient")
def handle_predict(data:PatientSysmptoms, db: Session = Depends(get_db)):
    request_df = pd.DataFrame([data.model_dump()])
    prediction = model.predict(request_df)
    predicted_class = int(prediction[0])

    new_log = TriageLog(
       pain_level = data.pain_level,
       heart_rate = data.heart_rate ,
       age = data.age,
       temperature = data.temperature,
       ai_prediction = predicted_class
    )
    db.add(new_log)
    db.commit()
    db.refresh(new_log)

    
    return {
        "Status": "Success",
        'Log_ID': new_log.id,
        "Predicted Level": predicted_class,
        "Predicted text": PRIORITY_MAP[predicted_class]
    }

@app.post('/correct_entry')
def correct_entry(data:Correctedlog, db:Session = Depends(get_db)):
    record = db.query(TriageLog).filter(TriageLog.id == data.log_id).first()
    if not record:
        return {
            'Status': "Error",
            'Message':f'Error locating the {data.log_id}'
        }
    record.human_correction = data.corrected_priority
    record.is_corrected = True

    db.commit()
    return {
        'Status': 'Success',
        'Message': f"{data.log_id} was successfully updated with human ground-truth. AI retraining flagged." 
    }

@app.get('/metrics', response_model = SystemMetrics)
def get_metrics(db:Session = Depends(get_db)):
    total_predictons = db.query(TriageLog).count()
    total_corrections = db.query(TriageLog).filter(TriageLog.is_corrected == True).count()
    error_rate = 0
    if total_predictons> 0:
       error_rate = (total_corrections / total_predictons)*100
    System_Status = "Healthy"
    if error_rate > 5.0:
        System_Status = "⚠️ WARNING: High Drift Detected. Retraining Required."

    return {
        "Status":"Success",
        "System_Health": System_Status,
        "Total_Predictions_Made": total_predictons,
        "total_corrections": total_corrections,
        "error_rate": f"{error_rate:.2f}%"
    }



