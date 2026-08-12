import os
from dotenv import load_dotenv
load_dotenv(override=True)

import mlflow
from fastapi import FastAPI, HTTPException, Request
from contextlib import asynccontextmanager
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from pydantic import BaseModel
from typing import Dict, List
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.extraction.chains import UnderwritingExtractionChain
from src.rag.vectorstore import PolicyVectorStore
from src.agentic.underwriting_graph import UnderwritingAgentGraph

# --- Rate Limiting Setup ---
limiter = Limiter(key_func=get_remote_address)

# --- Initialize Core Services globally ---
extraction_chain = UnderwritingExtractionChain()
vector_store = PolicyVectorStore()
agent_graph = UnderwritingAgentGraph(vector_store)

SESSION_HISTORIES: Dict[str, List[dict]] = {}

# --- Modern Lifespan Event Handler (Replaces @app.on_event) ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup tasks
    comprehensive_policies = [
        "AegisLend Policy 101: Maximum allowable Debt-to-Income (DTI) ratio is 43%. Exceeding this triggers automatic rejection.",
        "AegisLend Policy 102: Unskilled applicants with employment duration under 4 years must provide a verified guarantor or co-applicant.",
        "AegisLend Policy 103: A prior delayed credit history ('delayed previously') moves an application to CONDITIONAL status pending manual review.",
        "AegisLend Policy 104: Foreign workers seeking loans over 5,000 DM must possess a verified checking account balance above 200 DM.",
        "AegisLend Policy 105: Loans requested for 'repairs' or domestic appliances up to 7,000 DM qualify for expedited processing if savings exceed 500 DM.",
        "AegisLend Policy 106: Any applicant with active existing credits exceeding 3 accounts at competing banks requires senior credit officer sign-off.",
        "AegisLend Policy 107: Applicants utilizing real estate property assets receive a 0.5% interest rate reduction consideration.",
        "AegisLend Policy 108: Employment duration greater than 7 years in skilled or management roles waives standard co-applicant requirements.",
        "AegisLend Policy 109: Savings balances categorized as 'no known savings' combined with checking balances '<0' mandate immediate rejection.",
        "AegisLend Policy 110: Installment commitments exceeding 35% of disposable income represent extreme default risk and require secondary income verification."
    ]
    vector_store.build_index(comprehensive_policies)
    print(f"Successfully loaded and indexed {len(comprehensive_policies)} institutional policies with Cross-Encoder reranking.")
    yield
    # Shutdown tasks (if any) can go here

app = FastAPI(title="AegisLend Enterprise API", version="2.0.0", lifespan=lifespan)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# --- MLflow Configuration & Tracing ---
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI"))
mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT"))
mlflow.openai.autolog()
mlflow.langchain.autolog()

class ApplicationRequest(BaseModel):
    raw_text: str

class ChatRequest(BaseModel):
    session_id: str
    message: str

@app.get("/health")
@limiter.limit("10/minute")
def health_check(request: Request):
    return {"status": "healthy", "version": "2.0.0-hardened"}

@app.post("/underwrite")
@limiter.limit("5/minute")
def underwrite_application(request: Request, body: ApplicationRequest):
    try:
        result = extraction_chain.run_chain(body.raw_text)
        return {"status": "success", "data": result.dict()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat")
@limiter.limit("5/minute")
def chat_endpoint(request: Request, body: ChatRequest):
    try:
        if body.session_id not in SESSION_HISTORIES:
            SESSION_HISTORIES[body.session_id] = []
            
        SESSION_HISTORIES[body.session_id].append({"role": "user", "content": body.message})
        
        output = agent_graph.run(body.message, {})
        response_text = output["underwriting_decision"]
        
        SESSION_HISTORIES[body.session_id].append({"role": "assistant", "content": response_text})
        return {
            "session_id": body.session_id, 
            "response": response_text, 
            "sources": output["retrieved_policy_chunks"]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))