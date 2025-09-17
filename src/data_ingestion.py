from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
import pinecone
import boto3
import json
import os

class DataIngestionPipeline:
    def __init__(self):
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        
        # Initialize Pinecone
        pinecone.init(api_key=os.getenv("PINECONE_API_KEY"))
        self.vectorstore = PineconeVectorStore.from_existing_index(
            index_name=os.getenv("PINECONE_INDEX", "support-knowledge"),
            embedding=self.embeddings
        )
        
        self.s3 = boto3.client('s3')

    def process_documents(self, bucket: str, prefix: str = ""):
        """Process documents from S3 bucket"""
        objects = self.s3.list_objects_v2(Bucket=bucket, Prefix=prefix)
        
        for obj in objects.get('Contents', []):
            if obj['Key'].endswith('.txt') or obj['Key'].endswith('.json'):
                self._process_file(bucket, obj['Key'])

    def _process_file(self, bucket: str, key: str):
        """Process individual file"""
        response = self.s3.get_object(Bucket=bucket, Key=key)
        content = response['Body'].read().decode('utf-8')
        
        if key.endswith('.json'):
            data = json.loads(content)
            content = data.get('text', '') or data.get('content', '')
            metadata = {k: v for k, v in data.items() if k not in ['text', 'content']}
        else:
            metadata = {"source": key}
        
        # Split text into chunks
        chunks = self.text_splitter.split_text(content)
        
        # Create documents
        documents = [
            Document(
                page_content=chunk,
                metadata={**metadata, "chunk_id": i, "type": "support_doc"}
            )
            for i, chunk in enumerate(chunks)
        ]
        
        # Add to vector store
        self.vectorstore.add_documents(documents)
        print(f"Processed {len(documents)} chunks from {key}")

if __name__ == "__main__":
    pipeline = DataIngestionPipeline()
    pipeline.process_documents("your-support-docs-bucket")