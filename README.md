# Agentic RAG Application with LangChain & Kubernetes

## Architecture

This application reconstructs the original AWS Step Functions-based agentic AI system using:

- **LangChain**: Document processing and LLM interactions
- **LangGraph**: Workflow orchestration and state management
- **Pinecone**: Vector database for semantic search
- **OpenAI API**: Embeddings and LLM inference
- **AWS EKS**: Kubernetes deployment platform
- **AWS Services**: DynamoDB, SES, ECR

## Key Features

- **Autonomous Decision Making**: Hybrid search strategy selection
- **Multi-Step Reasoning**: Retrieval → Reranking → Synthesis pipeline
- **Tool Usage**: Pinecone search, OpenAI LLMs, AWS services
- **Memory & Context**: Conversation history management
- **Goal-Oriented**: Query answering with ticket escalation

## Setup

1. **Infrastructure**:
   ```bash
   cd terraform
   terraform init
   terraform apply
   ```

2. **Configure Secrets**:
   ```bash
   # Encode your API keys
   echo -n "your-openai-key" | base64
   echo -n "your-pinecone-key" | base64
   
   # Update kubernetes/secrets.yaml with encoded values
   ```

3. **Deploy**:
   ```bash
   chmod +x deploy.sh
   ./deploy.sh
   ```

## Usage

```python
import requests

response = requests.post("http://your-load-balancer/query", json={
    "query": "How do I reset my password?",
    "session_id": "user-123"
})

print(response.json())
```

## Components

- `src/agent.py`: Main agentic workflow using LangGraph
- `src/api.py`: FastAPI service wrapper
- `src/data_ingestion.py`: Document processing pipeline
- `kubernetes/`: K8s deployment configurations
- `terraform/`: AWS infrastructure as code