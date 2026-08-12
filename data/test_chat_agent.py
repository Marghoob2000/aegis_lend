import os
import pandas as pd
from sklearn.datasets import fetch_openml
import json
import requests
import uuid

DATA_FILE = "data/german_credit_data.csv"

def get_credit_dataset():
    if os.path.exists(DATA_FILE):
        return pd.read_csv(DATA_FILE)
    
    print("Downloading open-source German Credit dataset from OpenML...")
    data = fetch_openml(name='credit-g', version=1, as_frame=True, parser='auto')
    df = data.frame
    os.makedirs("data", exist_ok=True)
    df.to_csv(DATA_FILE, index=False)
    return df

def convert_row_to_text(row):
    """Translates a tabular dataset row into a highly detailed natural language paragraph."""
    text = (
        f"The applicant is a {row['age']}-year-old {row['personal_status']} seeking a loan of {row['credit_amount']} DM "
        f"over {row['duration']} months for the purpose of '{row['purpose']}'. "
        f"They are a '{row['foreign_worker']}' foreign worker employed as a '{row['job']}' with an employment duration of '{row['employment']}'. "
        f"They currently reside in '{row['housing']}' housing, having lived there for {row['residence_since']} years, and own property classified as '{row['property_magnitude']}'. "
        f"Their credit history is marked as '{row['credit_history']}', and they hold {row['existing_credits']} existing credit(s) at this bank. "
        f"Financially, their checking account status is '{row['checking_status']}' and savings are '{row['savings_status']}'. "
        f"Their installment commitment is {row['installment_commitment']}% of their disposable income. "
        f"They have '{row['other_parties']}' regarding guarantors/co-applicants, '{row['other_payment_plans']}' for other payment plans, "
        f"support {row['num_dependents']} dependent(s), and their telephone ownership status is '{row['own_telephone']}'."
    )
    return text

if __name__ == "__main__":
    df = get_credit_dataset()
    
    # We will test the same cherry-picked row to see how the Agentic RAG handles it
    cherry_picked_row = df.iloc[42]
    applicant_text = convert_row_to_text(cherry_picked_row)
    
    # Formulate a natural conversational prompt for the LangGraph agent
    chat_message = (
        f"Please evaluate this applicant against our internal AegisLend underwriting policies:\n\n"
        f"{applicant_text}\n\n"
        f"What is the final decision and why?"
    )
    
    print("\n--- CHAT AGENT QUERY ---")
    print(chat_message)
    print("------------------------\n")
    
    # Test your AegisLend chat endpoint
    endpoint_url = "http://192.168.50.125:8000/chat"
    
    # Generate a unique session ID for the conversational memory
    payload = {
        "session_id": str(uuid.uuid4()), 
        "message": chat_message
    }
    
    print(f"Sending to {endpoint_url}...")
    try:
        response = requests.post(endpoint_url, json=payload)
        response.raise_for_status()
        print("\n--- API RESPONSE ---")
        print(json.dumps(response.json(), indent=2))
    except requests.exceptions.RequestException as e:
        print(f"Failed to connect to the API: {e}")