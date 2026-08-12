from pydantic import BaseModel, Field
from typing import List, Optional

class EmploymentDetails(BaseModel):
    employer_name: str = Field(description="Name of the applicant's current employer")
    job_title: str = Field(description="Title or role of the applicant")
    employment_duration_years: float = Field(description="Years spent at the current job")
    monthly_income: float = Field(description="Verified monthly income in local currency")

class FinancialLiabilities(BaseModel):
    existing_loans_monthly: float = Field(description="Total monthly payments for existing loans (e.g., car, mortgage)")
    credit_card_debt: float = Field(description="Total outstanding credit card balance")
    active_defaults_count: int = Field(description="Number of active or past loan defaults")

class LoanApplicationSchema(BaseModel):
    applicant_name: str = Field(description="Full legal name of the applicant")
    cnic_or_id: str = Field(description="National ID or passport number")
    requested_loan_amount: float = Field(description="Total loan amount requested")
    requested_tenure_months: int = Field(description="Loan repayment duration in months")
    employment: EmploymentDetails
    liabilities: FinancialLiabilities
    calculated_dti_ratio: Optional[float] = Field(description="Debt-to-Income ratio if explicitly provided, else calculated later")

class UnderwritingExtractionResult(BaseModel):
    extracted_profile: LoanApplicationSchema
    risk_flags: List[str] = Field(description="List of immediate risk warnings identified from the profile (e.g., high DTI, short job tenure)")
    preliminary_assessment: str = Field(description="Short summary explaining the extracted data quality and initial risk posture")