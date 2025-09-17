#!/bin/bash

# Build and push Docker image
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin YOUR-ACCOUNT.dkr.ecr.us-east-1.amazonaws.com

docker build -t agentic-rag .
docker tag agentic-rag:latest YOUR-ACCOUNT.dkr.ecr.us-east-1.amazonaws.com/agentic-rag:latest
docker push YOUR-ACCOUNT.dkr.ecr.us-east-1.amazonaws.com/agentic-rag:latest

# Deploy to Kubernetes
kubectl apply -f kubernetes/secrets.yaml
kubectl apply -f kubernetes/deployment.yaml
kubectl apply -f kubernetes/hpa.yaml

echo "Deployment complete!"