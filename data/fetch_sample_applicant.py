import os
import pandas as pd
from sklearn.datasets import fetch_openml
import json
import requests

DATA_FILE = "data/german_credit_data.csv"

def get_credit_dataset():
    # Check if the dataset is already downloaded
    if os.path.exists(DATA_FILE):
        return pd.read_csv(DATA_FILE)
    
    print("Downloading open-source German Credit dataset from OpenML...")
    data = fetch_openml(name='credit-g', version=1, as_frame=True, parser='auto')
    df = data.frame
    
    os.makedirs("data", exist_ok=True)
    df.to_csv(DATA_FILE, index=False)
    print(f"Dataset successfully saved to {DATA_FILE}")
    
    return df

def convert_row_to_text(row):
    """Translates a tabular dataset row into a highly detailed natural language paragraph."""
    text = (
        f"The applicant is a {row['age']}-year-old {row['personal_status']} seeking a loan of {row['credit_amount']} DM "
        f"over {row['duration']} months for the purpose of '{row['purpose']}'. "
        f"They are a '{row['foreign_worker']}' foreign worker employed as a '{row['job']}' with an employment duration of '{row['employment']}'. "
        f"They currently reside in '{row['housing']}' housing, having lived there for {row['residence_since']} years, and own property classified as '{row['property_magnitude']}'. "
        f"Their credit history is marked as '{row['credit_history']}', and they hold {row['existing_credits']} existing credit(s) at this bank. "
        f"Financially, their checking account status is '{row['checking_status']}' and savings are '{row['savings_status']}'r. "
        f"Their installment commitment is {row['installment_commitment']}% of their disposable income. "
        f"They have '{row['other_parties']}' regarding guarantors/co-applicants, '{row['other_payment_plans']}' for other payment plans, "
        f"support {row['num_dependents']} dependent(s), and their telephone ownership status is '{row['own_telephone']}'."
    )
    return text

if __name__ == "__main__":
    # 1. Load the dataset
    df = get_credit_dataset()
    
    # 2. Randomly select an applicant row using pandas sample(1)
    random_row = df.sample(1).iloc[0]
    applicant_text = convert_row_to_text(random_row)
    
    print("\n--- RANDOMLY SAMPLED APPLICANT TEXT ---")
    print(applicant_text)
    print("---------------------------------------\n")
    
    # 3. Test your AegisLend endpoint
    endpoint_url = "http://192.168.50.125:8000/underwrite"
    payload = {"raw_text": applicant_text}
    
    print(f"Sending to {endpoint_url}...")
    try:
        response = requests.post(endpoint_url, json=payload)
        response.raise_for_status()
        print("\n--- API RESPONSE ---")
        print(json.dumps(response.json(), indent=2))
    except requests.exceptions.RequestException as e:
        print(f"Failed to connect to the API: {e}")