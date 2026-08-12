import streamlit as st
import requests
import json
import uuid
import pandas as pd
import os

# Connect to your local FastAPI server
API_URL = "http://192.168.50.125:8000"
DATA_FILE = "data/german_credit_data.csv"

st.set_page_config(page_title="AegisLend AI Underwriting", page_icon="🛡️", layout="wide")

@st.cache_data
def load_credit_dataset():
    """Loads the local dataset for live demo testing."""
    if os.path.exists(DATA_FILE):
        return pd.read_csv(DATA_FILE)
    return None

def convert_row_to_text(row):
    """Converts a dataframe row into a natural language applicant profile."""
    return (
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

# --- Sidebar Navigation ---
st.sidebar.title("🛡️ AegisLend Menu")
app_mode = st.sidebar.radio("Select Module:", ["1. Structured Extraction", "2. Agentic RAG Evaluator"])
st.sidebar.markdown("---")
st.sidebar.caption("Powered by gpt-oss-20b & LangGraph")

# --- Module 1: Structured Extraction ---
if app_mode == "1. Structured Extraction":
    st.title("📄 Applicant Profile Extraction")
    st.markdown("Extract structured Pydantic schemas and identify baseline risk flags from unstructured applications.")

    df = load_credit_dataset()
    
    # Initialize session state for the random applicant text if not present
    if "random_applicant_text" not in st.session_state:
        if df is not None and not df.empty:
            st.session_state.random_applicant_text = convert_row_to_text(df.sample(1).iloc[0])
        else:
            st.session_state.random_applicant_text = "Dataset not found. Please type application details manually."

    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Input Application")
        
        # Button to randomize the applicant profile
        if df is not None:
            if st.button("🎲 Load Random Applicant"):
                st.session_state.random_applicant_text = convert_row_to_text(df.sample(1).iloc[0])
                st.rerun()

        raw_text = st.text_area("Raw Applicant Text:", value=st.session_state.random_applicant_text, height=250)
        
        if st.button("Extract & Analyze Data", type="primary"):
            with st.spinner("Extracting parameters via gpt-oss-20b..."):
                try:
                    response = requests.post(f"{API_URL}/underwrite", json={"raw_text": raw_text})
                    response.raise_for_status()
                    st.session_state.extraction_result = response.json()
                except Exception as e:
                    st.error(f"API Connection Error: {e}")

    with col2:
        st.subheader("Extracted JSON Schema")
        if "extraction_result" in st.session_state:
            result_data = st.session_state.extraction_result.get("data", {})
            
            st.markdown("**Risk Flags Identified:**")
            for flag in result_data.get("risk_flags", []):
                st.warning(flag, icon="⚠️")
                
            st.markdown("**Preliminary Assessment:**")
            st.info(result_data.get("preliminary_assessment", "N/A"))
            
            st.markdown("**Structured Data:**")
            st.json(result_data.get("extracted_profile", {}))

# --- Module 2: Agentic RAG Evaluator ---
elif app_mode == "2. Agentic RAG Evaluator":
    st.title("💬 Agentic Policy Evaluator")
    st.markdown("Multi-hop reasoning agent evaluating applications against retrieved FAISS vector policies.")

    # Initialize chat session
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "sources" in msg and msg["sources"]:
                with st.expander("View Retrieved Policies"):
                    for source in msg["sources"]:
                        st.caption(f"- {source}")

    # Chat Input
    if prompt := st.chat_input("Submit an applicant profile for underwriting evaluation..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Agent routing and evaluating policies..."):
                try:
                    payload = {
                        "session_id": st.session_state.session_id,
                        "message": prompt
                    }
                    response = requests.post(f"{API_URL}/chat", json=payload)
                    response.raise_for_status()
                    data = response.json()
                    
                    st.markdown(data["response"])
                    if data.get("sources"):
                        with st.expander("View Retrieved Policies"):
                            for source in data["sources"]:
                                st.caption(f"- {source}")
                                
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": data["response"],
                        "sources": data.get("sources", [])
                    })
                except Exception as e:
                    st.error(f"API Connection Error: {e}")