import sys
import os
import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Add parent directory to path to import ml_engine and digital_twin
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml_engine.lstm_network.model import SepsisLSTM
from ml_engine.survival_analysis.model import DeepSurv
from ml_engine.organ_failure.model import OrganFailureModel
from digital_twin.engine import DigitalTwinSimulator
from backend.llm.rag import MedicalLLM

app = FastAPI(
    title="SEPSYS-AI Backend",
    description="Real-Time Sepsis Early Warning & ICU Digital Twin Platform MVP",
    version="1.0.0"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model references
models = {}
digital_twin = None
llm_rag = None

@app.on_event("startup")
async def startup_event():
    global models, digital_twin, llm_rag
    print("Loading PyTorch Models...")
    # Initialize with random weights for MVP demonstration
    models['sepsis'] = SepsisLSTM(input_dim=6)
    models['sepsis'].eval()
    
    models['survival'] = DeepSurv(input_dim=6)
    models['survival'].eval()
    
    models['organ_failure'] = OrganFailureModel(input_dim=6)
    models['organ_failure'].eval()
    
    digital_twin = DigitalTwinSimulator(models)
    llm_rag = MedicalLLM()
    print("Models loaded successfully.")

class PatientData(BaseModel):
    patient_id: str
    vitals: list  # Expected flat list of 6 vitals for MVP

@app.get("/health")
async def health_check():
    return {"status": "ok", "message": "SEPSYS-AI Backend is running with loaded ML models"}

@app.post("/sepsis")
async def predict_sepsis(data: PatientData):
    try:
        # Create a mock tensor batch of size 1 and seq_len 1
        tensor_data = torch.tensor([[data.vitals]], dtype=torch.float32)
        with torch.no_grad():
            prob = models['sepsis'](tensor_data).item()
        
        risk_category = "High" if prob > 0.7 else "Medium" if prob > 0.4 else "Low"
        return {"status": "success", "sepsis_prob": round(prob, 3), "confidence": 0.85, "risk_category": risk_category}
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.post("/mortality")
async def predict_mortality(data: PatientData):
    try:
        tensor_data = torch.tensor([data.vitals], dtype=torch.float32)
        with torch.no_grad():
            hazard_score = models['survival'](tensor_data).item()
        
        # Mocking survival curve based on hazard
        base_survival = [0.99, 0.95, 0.85, 0.75, 0.60]
        survival_curve = [max(0, s - (hazard_score * 0.1)) for s in base_survival]
        
        return {"status": "success", "icu_mortality_risk": round(hazard_score, 3), "survival_curve": survival_curve}
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.post("/organ-failure")
async def predict_organ_failure(data: PatientData):
    try:
        tensor_data = torch.tensor([data.vitals], dtype=torch.float32)
        with torch.no_grad():
            risks = models['organ_failure'](tensor_data)
        
        return {"status": "success", "risks": {k: round(v.item(), 3) for k, v in risks.items()}}
    except Exception as e:
        return {"status": "error", "message": str(e)}

class SimulationData(BaseModel):
    patient_id: str
    vitals: list
    treatment: str

@app.post("/simulate")
async def simulate_treatment(data: SimulationData):
    try:
        # Convert list to dict for heuristic shifts
        keys = ['heart_rate', 'respiratory_rate', 'mean_arterial_pressure', 'temperature', 'wbc', 'lactate']
        current_state = dict(zip(keys, data.vitals))
        
        simulated_state, risk_reduction = digital_twin.simulate_treatment(current_state, data.treatment)
        
        # Run forward pass on simulated state
        sim_vitals = [simulated_state[k] for k in keys]
        sim_tensor = torch.tensor([[sim_vitals]], dtype=torch.float32)
        with torch.no_grad():
            new_prob = models['sepsis'](sim_tensor).item()
            
        return {
            "status": "success", 
            "simulated_treatment": data.treatment, 
            "expected_risk_reduction": round(risk_reduction, 3),
            "new_sepsis_prob": round(new_prob, 3)
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}

class ReportData(BaseModel):
    patient_id: str
    sepsis_prob: float

@app.post("/report")
async def generate_report(data: ReportData):
    try:
        report = llm_rag.generate_clinical_report(
            {"patient_id": data.patient_id}, 
            {"sepsis_prob": data.sepsis_prob}
        )
        return {"status": "success", "report": report}
    except Exception as e:
         return {"status": "error", "message": str(e)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
