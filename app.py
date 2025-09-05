import streamlit as st
import pickle
import pandas as pd

@st.cache_resource
def load_model():
    return pickle.load(open("/content/rfc_model (1).pkl", "rb"))

model = load_model()

FEATURES = ['Gender','Car_Owner','Property_owner','Annual_income','Income_type',
            'Education','Marital_status','Housing_type','Work_Phone','Phone',
            'Email_ID','Occupation_type','Family_Members','Age_in_years','Experience_years']

st.title("💳 Credit Card Approval Prediction")
st.write("0 = Approved, 1 = Not Approved")

Gender = st.selectbox("Gender", ["Male","Female","Other"])
Car_Owner = st.selectbox("Car Owner", ["Yes","No"])
Property_owner = st.selectbox("Property Owner", ["Yes","No"])
Annual_income = st.number_input("Annual Income", min_value=0, value=50000)
Income_type = st.text_input("Income Type","Working")
Education = st.text_input("Education","Higher education")
Marital_status = st.text_input("Marital Status","Married")
Housing_type = st.text_input("Housing Type","House / apartment")
Work_Phone = st.selectbox("Work Phone", ["Yes","No"])
Phone = st.selectbox("Phone", ["Yes","No"])
Email_ID = st.selectbox("Email ID", ["Yes","No"])
Occupation_type = st.text_input("Occupation Type","Managers")
Family_Members = st.number_input("Family Members", min_value=0, value=2)
Age_in_years = st.number_input("Age", min_value=18, value=35)
Experience_years = st.number_input("Experience (years)", min_value=0, value=8)

if st.button("Predict"):
    row = pd.DataFrame([{
        'Gender': Gender,
        'Car_Owner': Car_Owner,
        'Property_owner': Property_owner,
        'Annual_income': Annual_income,
        'Income_type': Income_type,
        'Education': Education,
        'Marital_status': Marital_status,
        'Housing_type': Housing_type,
        'Work_Phone': Work_Phone,
        'Phone': Phone,
        'Email_ID': Email_ID,
        'Occupation_type': Occupation_type,
        'Family_Members': Family_Members,
        'Age_in_years': Age_in_years,
        'Experience_years': Experience_years
    }], columns=FEATURES)

    proba_not_approved = model.predict_proba(row)[:,1][0]
    pred = model.predict(row)[0]

    if pred == 0:
        st.success(f"✅ Approved (prob={1-proba_not_approved:.2%})")
    else:
        st.error(f"❌ Not Approved (prob={proba_not_approved:.2%})")
