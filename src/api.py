from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from agent import AgenticRAGAgent
import uuid
import os

app = FastAPI(title="Agentic RAG API")
agent = AgenticRAGAgent()

class QueryRequest(BaseModel):
    query: str
    session_id: str = None

class QueryResponse(BaseModel):
    answer: str
    sources: list
    session_id: str
    monitoring: dict

@app.post("/query", response_model=QueryResponse)
async def process_query(request: QueryRequest):
    try:
        session_id = request.session_id or str(uuid.uuid4())
        result = agent.process_query(request.query, session_id)
        return QueryResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)