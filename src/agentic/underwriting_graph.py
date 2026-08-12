import os
from openai import OpenAI
from typing import TypedDict, List
from langgraph.graph import StateGraph, END
from src.rag.vectorstore import PolicyVectorStore

class UnderwritingState(TypedDict):
    applicant_query: str
    extracted_data: dict
    retrieved_policy_chunks: List[str]
    underwriting_decision: str

class UnderwritingAgentGraph:
    def __init__(self, vector_store: PolicyVectorStore):
        self.vector_store = vector_store
        self.workflow = self._build_graph()
        # Initialize client with your internal gateway credentials
        self.client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_API_URL")
        )
        self.model = os.getenv("OPENAI_MODEL")

    def _retrieve_policy_step(self, state: UnderwritingState) -> UnderwritingState:
        query = state["applicant_query"]
        results = self.vector_store.search(query, top_k=3)
        state["retrieved_policy_chunks"] = [r["source_chunk"] for r in results]
        return state

    def _decision_step(self, state: UnderwritingState) -> UnderwritingState:
        policy_context = "\n".join(state["retrieved_policy_chunks"]) if state["retrieved_policy_chunks"] else "No specific policies retrieved."
        
        system_prompt = (
            "You are an expert AegisLend underwriting agent. "
            "Evaluate the applicant's profile strictly against the retrieved internal policies. "
            "State your final decision clearly (APPROVED, CONDITIONAL, or REJECTED) and provide a concise rationale citing policy rules."
        )
        
        user_prompt = (
            f"Applicant Profile and Query:\n{state['applicant_query']}\n\n"
            f"Retrieved Internal Policies:\n{policy_context}"
        )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.2
        )

        state["underwriting_decision"] = response.choices[0].message.content
        return state

    def _build_graph(self):
        graph = StateGraph(UnderwritingState)
        graph.add_node("retrieve_policy", self._retrieve_policy_step)
        graph.add_node("evaluate_risk", self._decision_step)
        graph.set_entry_point("retrieve_policy")
        graph.add_edge("retrieve_policy", "evaluate_risk")
        graph.add_edge("evaluate_risk", END)
        return graph.compile()

    def run(self, query: str, data: dict) -> dict:
        initial_state = {
            "applicant_query": query,
            "extracted_data": data,
            "retrieved_policy_chunks": [],
            "underwriting_decision": ""
        }
        return self.workflow.invoke(initial_state)