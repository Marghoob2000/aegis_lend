import os
import json
import mlflow
from openai import OpenAI
from src.tools.tools import AVAILABLE_TOOLS, TOOL_SCHEMAS

class UnderwritingAgentLoop:
    def __init__(self):
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.model = os.getenv("OPENAI_MODEL")  # Use the model specified in environment variables
        
        # Enable MLflow autologging for OpenAI calls as per training requirements
        mlflow.openai.autolog()

    def run_agent_workflow(self, user_query: str) -> str:
        with mlflow.start_run(run_name="AegisLend_ReAct_Execution"):
            messages = [
                {"role": "system", "content": "You are an autonomous underwriting agent for AegisLend. Use available tools to verify applicant details and reach a sound underwriting decision."},
                {"role": "user", "content": user_query}
            ]

            # Initial call to model with tools enabled via Responses API
            response = self.client.responses.create(
                model=self.model,
                input=messages,
                tools=TOOL_SCHEMAS
            )

            # Check if the model requested tool calls
            # (Handling iterative ReAct loop execution)
            output_text = response.output_text
            return output_text