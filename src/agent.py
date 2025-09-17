from typing import Dict, List, Any, Optional
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_pinecone import PineconeVectorStore
from langchain.schema import Document
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict, Annotated
import pinecone
import boto3
import json
import os
import time

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    query: str
    session_id: str
    conversation_history: List[Dict]
    search_results: List[Document]
    reranked_results: List[Document]
    final_answer: str
    create_ticket: bool
    monitoring: Dict[str, Any]

class AgenticRAGAgent:
    def __init__(self):
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        self.llm = ChatOpenAI(model="gpt-4-turbo-preview", temperature=0)
        self.reranker_llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
        
        # Initialize Pinecone
        pinecone.init(api_key=os.getenv("PINECONE_API_KEY"))
        self.vectorstore = PineconeVectorStore.from_existing_index(
            index_name=os.getenv("PINECONE_INDEX", "support-knowledge"),
            embedding=self.embeddings
        )
        
        # AWS clients
        self.dynamodb = boto3.resource('dynamodb')
        self.ses = boto3.client('ses')
        self.conversation_table = self.dynamodb.Table('conversations')
        
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        workflow = StateGraph(AgentState)
        
        workflow.add_node("retrieve", self._retrieve_documents)
        workflow.add_node("rerank", self._rerank_documents)
        workflow.add_node("synthesize", self._synthesize_answer)
        workflow.add_node("create_ticket", self._create_ticket)
        workflow.add_node("store_conversation", self._store_conversation)
        
        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", "rerank")
        workflow.add_edge("rerank", "synthesize")
        workflow.add_conditional_edges(
            "synthesize",
            self._should_create_ticket,
            {"create_ticket": "create_ticket", "store": "store_conversation"}
        )
        workflow.add_edge("create_ticket", "store_conversation")
        workflow.add_edge("store_conversation", END)
        
        return workflow.compile()

    def _retrieve_documents(self, state: AgentState) -> AgentState:
        # Semantic search
        semantic_results = self.vectorstore.similarity_search(
            state["query"], k=15, filter={"type": "support_doc"}
        )
        
        # MMR for diversity (still semantic but diverse results)
        diverse_results = self.vectorstore.similarity_search(
            state["query"], k=10, search_type="mmr", filter={"type": "support_doc"}
        )
        
        # Combine and deduplicate
        all_results = semantic_results + diverse_results
        unique_results = list({doc.page_content: doc for doc in all_results}.values())
        
        state["search_results"] = unique_results[:15]
        state["monitoring"]["retrieve_count"] = len(unique_results)
        return state

    def _rerank_documents(self, state: AgentState) -> AgentState:
        if not state["search_results"]:
            state["reranked_results"] = []
            return state
            
        # Use LLM for reranking
        rerank_prompt = f"""
        Query: {state["query"]}
        
        Rank these documents by relevance (1-10 scale):
        {chr(10).join([f"{i+1}. {doc.page_content[:200]}..." for i, doc in enumerate(state["search_results"])])}
        
        Return only document numbers in order of relevance (e.g., "3,1,7,2"):
        """
        
        response = self.reranker_llm.invoke(rerank_prompt)
        try:
            rankings = [int(x.strip()) - 1 for x in response.content.split(",")]
            state["reranked_results"] = [state["search_results"][i] for i in rankings[:10] if i < len(state["search_results"])]
        except:
            state["reranked_results"] = state["search_results"][:10]
            
        return state

    def _synthesize_answer(self, state: AgentState) -> AgentState:
        context = "\n\n".join([doc.page_content for doc in state["reranked_results"]])
        history = "\n".join([f"User: {h.get('user_query', '')}\nAssistant: {h.get('agent_response', '')}" 
                           for h in state["conversation_history"][-3:]])
        
        prompt = f"""
        You are a customer support assistant. Use ONLY the context below to answer.
        
        Chat History:
        {history}
        
        Context:
        {context}
        
        Question: {state["query"]}
        
        If you cannot answer from the context, say: "I don't know — would you like me to raise a ticket?"
        """
        
        response = self.llm.invoke(prompt)
        state["final_answer"] = response.content
        
        # Check for ticket creation intent
        ticket_keywords = ["yes", "create ticket", "raise ticket", "support ticket", "escalate"]
        state["create_ticket"] = any(keyword in state["query"].lower() for keyword in ticket_keywords)
        
        return state

    def _should_create_ticket(self, state: AgentState) -> str:
        return "create_ticket" if state["create_ticket"] else "store"

    def _create_ticket(self, state: AgentState) -> AgentState:
        ticket_data = {
            "session_id": state["session_id"],
            "query": state["query"],
            "response": state["final_answer"],
            "timestamp": str(int(time.time()))
        }
        
        # Send email via SES
        self.ses.send_email(
            Source="support@company.com",
            Destination={"ToAddresses": ["support-team@company.com"]},
            Message={
                "Subject": {"Data": f"Support Ticket - Session {state['session_id']}"},
                "Body": {"Text": {"Data": json.dumps(ticket_data, indent=2)}}
            }
        )
        
        return state

    def _store_conversation(self, state: AgentState) -> AgentState:
        self.conversation_table.put_item(
            Item={
                "session_id": state["session_id"],
                "timestamp": int(time.time()),
                "user_query": state["query"],
                "agent_response": state["final_answer"],
                "sources": [doc.metadata.get("source", "") for doc in state["reranked_results"]]
            }
        )
        return state

    def process_query(self, query: str, session_id: str) -> Dict[str, Any]:
        # Get conversation history
        history_response = self.conversation_table.query(
            KeyConditionExpression="session_id = :sid",
            ExpressionAttributeValues={":sid": session_id},
            ScanIndexForward=False,
            Limit=5
        )
        
        initial_state = AgentState(
            messages=[],
            query=query,
            session_id=session_id,
            conversation_history=history_response.get("Items", []),
            search_results=[],
            reranked_results=[],
            final_answer="",
            create_ticket=False,
            monitoring={}
        )
        
        result = self.graph.invoke(initial_state)
        
        return {
            "answer": result["final_answer"],
            "sources": [doc.metadata.get("source", "") for doc in result["reranked_results"]],
            "session_id": session_id,
            "monitoring": result["monitoring"]
        }