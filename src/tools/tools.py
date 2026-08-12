import json

def calculate_dti(monthly_income: float, monthly_debt_payments: float) -> str:
    """Calculates the Debt-to-Income (DTI) ratio percentage."""
    if monthly_income <= 0:
        return json.dumps({"error": "Monthly income must be greater than zero."})
    dti = (monthly_debt_payments / monthly_income) * 100
    return json.dumps({
        "monthly_income": monthly_income,
        "monthly_debt_payments": monthly_debt_payments,
        "dti_percentage": round(dti, 2),
        "status": "High Risk" if dti > 43.0 else "Acceptable"
    })

def check_credit_score_tier(credit_score: int) -> str:
    """Evaluates the credit score tier and eligibility status."""
    if credit_score < 580:
        tier = "Poor (High Risk)"
        eligible = False
    elif credit_score < 670:
        tier = "Fair (Conditional)"
        eligible = True
    elif credit_score < 740:
        tier = "Good (Standard)"
        eligible = True
    else:
        tier = "Excellent (Preferred)"
        eligible = True
        
    return json.dumps({
        "credit_score": credit_score,
        "tier": tier,
        "eligible_for_standard_rate": eligible
    })

def verify_fraud_database(cnic_or_id: str) -> str:
    """Simulates checking a national fraud/default database."""
    # Simulated blacklist check for demonstration
    blacklisted_ids = ["42101-1234567-1", "35202-9876543-2"]
    is_flagged = cnic_or_id in blacklisted_ids
    return json.dumps({
        "cnic_or_id": cnic_or_id,
        "flagged_in_fraud_db": is_flagged,
        "action_required": "Manual Review" if is_flagged else "Clear"
    })

# Map tool names to actual functions for execution
AVAILABLE_TOOLS = {
    "calculate_dti": calculate_dti,
    "check_credit_score_tier": check_credit_score_tier,
    "verify_fraud_database": verify_fraud_database
}

# JSON tool schema definitions for the Responses API
TOOL_SCHEMAS = [
    {
        "type": "function",
        "name": "calculate_dti",
        "description": "Calculate the Debt-to-Income (DTI) ratio for the applicant.",
        "parameters": {
            "type": "object",
            "properties": {
                "monthly_income": {"type": "number", "description": "Applicant's verified monthly income."},
                "monthly_debt_payments": {"type": "number", "description": "Total monthly recurring debt obligations."}
            },
            "required": ["monthly_income", "monthly_debt_payments"]
        }
    },
    {
        "type": "function",
        "name": "check_credit_score_tier",
        "description": "Evaluate credit score tier and loan eligibility.",
        "parameters": {
            "type": "object",
            "properties": {
                "credit_score": {"type": "integer", "description": "Numerical credit score (300-850)."}
            },
            "required": ["credit_score"]
        }
    },
    {
        "type": "function",
        "name": "verify_fraud_database",
        "description": "Check if an applicant's CNIC/ID is flagged in the national fraud registry.",
        "parameters": {
            "type": "object",
            "properties": {
                "cnic_or_id": {"type": "string", "description": "Applicant CNIC or passport number."}
            },
            "required": ["cnic_or_id"]
        }
    }
]