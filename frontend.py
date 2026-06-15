import streamlit as st
from advanced_credit_model import CreditScoringPipeline as CSP 
import pandas as pd
import os
import streamlit as st

st.set_page_config(page_title="Applicant Data Collection", layout="wide")

st.title("Loan Applicant Information Portal")
st.write("Please enter the applicant details below to generate the structured data.")

with st.form("applicant_form"):
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("Personal & Employment")
        age = st.number_input("Age", min_value=18, max_value=100, value=35)
        gender = st.selectbox("Gender", options=["Female", "Male", "Other"])
        employment_status = st.selectbox("Employment Status", options=["Employed", "Unemployed", "Self-Employed", "Student"])
        annual_income = st.number_input("Annual Income (₹/$)", min_value=0, value=750000, step=10000)
        loan_application_amount = st.number_input("Loan Application Amount", min_value=0, value=500000, step=10000)

    with col2:
        st.subheader("Banking & Transactions")
        account_age_months = st.number_input("Account Age (Months)", min_value=0, value=48)
        avg_monthly_balance = st.number_input("Average Monthly Balance", min_value=0, value=45000, step=1000)
        num_deposits_per_month = st.number_input("Deposits per Month", min_value=0, value=3)
        avg_deposit_amount = st.number_input("Average Deposit Amount", min_value=0, value=25000, step=1000)
        debit_card_usage_frequency = st.number_input("Debit Card Usage Frequency (Monthly)", min_value=0, value=15)
        debit_card_spending = st.number_input("Debit Card Spending (Monthly)", min_value=0, value=12000, step=1000)
        mobile_banking_logins = st.number_input("Mobile Banking Logins (Monthly)", min_value=0, value=20)
        online_transfer_frequency = st.number_input("Online Transfer Frequency (Monthly)", min_value=0, value=5)
        atm_withdrawal_frequency = st.number_input("ATM Withdrawal Frequency (Monthly)", min_value=0, value=2)

    with col3:
        st.subheader("Credit & History")
        credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=780)
        num_open_loans = st.number_input("Number of Open Loans", min_value=0, value=1)
        total_outstanding_debt = st.number_input("Total Outstanding Debt", min_value=0, value=150000, step=5000)
        late_payment_count = st.number_input("Late Payment Count", min_value=0, value=0)
        loan_default_history = st.selectbox("Loan Default History", options=[0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
        fraud_flag = st.selectbox("Fraud Flag", options=[0, 1], format_func=lambda x: "No" if x == 0 else "Yes")

    submit_button = st.form_submit_button(label="Generate")

if submit_button:
    datain = {
        'age': age,
        'gender': gender,
        'employment_status': employment_status,
        'annual_income': annual_income,
        'account_age_months': account_age_months,
        'avg_monthly_balance': avg_monthly_balance,
        'num_deposits_per_month': num_deposits_per_month,
        'avg_deposit_amount': avg_deposit_amount,
        'debit_card_usage_frequency': debit_card_usage_frequency,
        'debit_card_spending': debit_card_spending,
        'mobile_banking_logins': mobile_banking_logins,
        'online_transfer_frequency': online_transfer_frequency,
        'atm_withdrawal_frequency': atm_withdrawal_frequency,
        'credit_score': credit_score,
        'num_open_loans': num_open_loans,
        'total_outstanding_debt': total_outstanding_debt,
        'late_payment_count': late_payment_count,
        'loan_default_history': loan_default_history,
        'fraud_flag': fraud_flag,
        'loan_application_amount': loan_application_amount
    }
    
    st.session_state['applicant_data'] = datain
    
    st.success("Dictionary successfully created and stored!")
    

    CSPO = CSP()

    prediction = CSPO.predict(datain)
    
    cat = prediction['Credit Risk Category']
    rec = prediction['Approval Recommendation']
    pro = prediction['Probability Score (0-1)']

    df = pd.DataFrame([datain])


    df.to_csv(
    "Newdata.csv",
    mode="a",
    header=not os.path.exists("Newdata.csv"),
    index=False
    )
    st.write(f"Category: {cat}")
    st.write(f"Recomandation: {rec}")
    st.write(f"Probability: {pro}")

    st.write(datain)