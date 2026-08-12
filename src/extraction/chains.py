import os
import json
from openai import OpenAI
from src.extraction.schemas import UnderwritingExtractionResult

class UnderwritingExtractionChain:
    def __init__(self):
        # Configure client to use your internal Melior ITS endpoint
        self.client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_API_URL")  
        )
        self.model = os.getenv("OPENAI_MODEL") 

    def run_chain(self, raw_applicant_text: str) -> UnderwritingExtractionResult:
        # Pass the schema directly into the system prompt to instruct the OSS model
        schema_json = UnderwritingExtractionResult.model_json_schema()
        
        system_instruction = (
            "You are an expert credit underwriting assistant for AegisLend. "
            "Extract structured applicant data, identify risk flags, and provide a preliminary assessment. "
            f"You MUST return ONLY a valid JSON object matching this strict schema:\n{json.dumps(schema_json)}"
        )

        # Standard Chat Completions API (Supported by LiteLLM/vLLM)
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": f"Applicant Details:\n\n{raw_applicant_text}"}
            ],
            response_format={"type": "json_object"},
            temperature=0.1 # Low temperature for strict data extraction
        )

        # Parse the JSON response back into the Pydantic model
        output_data = json.loads(response.choices[0].message.content)
        return UnderwritingExtractionResult(**output_data)