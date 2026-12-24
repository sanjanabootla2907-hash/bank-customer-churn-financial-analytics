import os, json
import numpy as np
import pandas as pd
import streamlit as st
import joblib
import plotly.express as px
from train_model import add_features

st.set_page_config(page_title="Bank Churn Financial Risk",page_icon="🏦",layout="wide")
st.title("🏦 Bank Customer Churn — Financial Risk Intelligence")
st.caption("Financial analyst dashboard | Predictive churn, customer risk and retention economics")
MODEL="models/best_churn_model.joblib"
METRICS="models/model_metrics.csv"
DEFAULT="data/sample_bank_churn_synthetic.csv"

@st.cache_resource
def load_model():
    return joblib.load(MODEL) if os.path.exists(MODEL) else None

@st.cache_data
def load_data(path):
    return pd.read_csv(path)

with st.sidebar:
    st.header("Data & assumptions")
    uploaded=st.file_uploader("Upload bank churn CSV",type=["csv"])
    data_path=uploaded if uploaded is not None else DEFAULT
    annual_value=st.number_input("Estimated annual contribution per customer (₹)",min_value=0.0,value=12000.0,step=500.0)
    retention_cost=st.number_input("Retention offer cost per targeted customer (₹)",min_value=0.0,value=1500.0,step=100.0)
    save_rate=st.slider("Expected save rate from campaign",0.0,1.0,0.25,0.05)
    threshold=st.slider("High-risk probability threshold",0.05,0.95,0.50,0.05)

df=load_data(data_path)
st.info("The included sample data is synthetic and for demonstration only. Replace it with authorized bank data before business use.")
required=["CreditScore","Geography","Gender","Age","Tenure","Balance","NumOfProducts","HasCrCard","IsActiveMember","EstimatedSalary","Exited"]
if not set(required).issubset(df.columns):
    st.error("CSV is missing required columns. See README for the required schema."); st.stop()

model=load_model()
if model is None:
    st.warning("Model not found. Run `python train_model.py` in the project folder, then refresh this page."); st.stop()

x=add_features(df).drop(columns=["Exited","CustomerId","Surname"],errors="ignore")
probs=model.predict_proba(x)[:,1]
scored=df.copy()
scored["ChurnProbability"]=probs
scored["RiskBand"]=pd.cut(probs,bins=[-0.001,threshold,0.75,1.0],labels=["Low","Medium","High"])
high=scored[scored["ChurnProbability"]>=threshold]
expected_loss=float(high["ChurnProbability"].sum()*annual_value)
campaign_cost=len(high)*retention_cost
expected_saved=high["ChurnProbability"].sum()*save_rate*annual_value
net_value=expected_saved-campaign_cost

tabs=st.tabs(["Overview","Customer Risk Calculator","Risk Distribution","Financial Impact","Feature Insights","What-if Simulator"])
with tabs[0]:
    a,b,c,d=st.columns(4)
    a.metric("Customers scored",f"{len(scored):,}")
    b.metric("High-risk customers",f"{len(high):,}")
    c.metric("Expected annual value at risk",f"₹{expected_loss:,.0f}")
    d.metric("Estimated campaign net value",f"₹{net_value:,.0f}")
    st.subheader("Risk profile")
    st.plotly_chart(px.histogram(scored,x="ChurnProbability",nbins=25,title="Predicted churn probability distribution"),use_container_width=True)
    st.subheader("Highest-risk customers")
    show=[c for c in ["CustomerId","Geography","Age","Tenure","NumOfProducts","IsActiveMember","ChurnProbability","RiskBand"] if c in scored]
    st.dataframe(scored.sort_values("ChurnProbability",ascending=False)[show].head(20),use_container_width=True)

with tabs[1]:
    st.subheader("Individual customer churn risk")
    with st.form("customer_form"):
        c1,c2,c3=st.columns(3)
        credit=c1.slider("Credit score",300,900,650)
        age=c1.slider("Age",18,100,40)
        tenure=c1.slider("Tenure (years)",0,10,5)
        geo=c2.selectbox("Geography",["France","Spain","Germany"])
        gender=c2.selectbox("Gender",["Female","Male"])
        balance=c2.number_input("Balance (₹)",0.0,10000000.0,50000.0,1000.0)
        salary=c2.number_input("Estimated annual salary (₹)",0.0,10000000.0,60000.0,1000.0)
        products=c3.selectbox("Number of products",[1,2,3,4])
        card=c3.selectbox("Has credit card",[0,1],format_func=lambda v:"Yes" if v else "No")
        active=c3.selectbox("Active member",[0,1],format_func=lambda v:"Yes" if v else "No")
        go=st.form_submit_button("Calculate churn risk")
    if go:
        one=pd.DataFrame([{"CreditScore":credit,"Geography":geo,"Gender":gender,"Age":age,"Tenure":tenure,
            "Balance":balance,"NumOfProducts":products,"HasCrCard":card,"IsActiveMember":active,"EstimatedSalary":salary}])
        p=float(model.predict_proba(add_features(one))[:,1][0])
        st.metric("Predicted churn probability",f"{p:.1%}")
        st.progress(min(max(p,0),1))
        st.write("Risk category:", "High" if p>=threshold else ("Medium" if p>=.30 else "Low"))
        st.caption("This is a model estimate, not a certainty or an individual credit decision.")

with tabs[2]:
    st.plotly_chart(px.histogram(scored,x="RiskBand",color="RiskBand",title="Customers by risk band"),use_container_width=True)
    st.plotly_chart(px.box(scored,x="RiskBand",y="ChurnProbability",title="Probability by risk band"),use_container_width=True)

with tabs[3]:
    st.subheader("Retention economics (scenario estimates)")
    st.write(f"Customers targeted: **{len(high):,}**")
    st.write(f"Expected churn-related annual contribution at risk: **₹{expected_loss:,.2f}**")
    st.write(f"Campaign cost: **₹{campaign_cost:,.2f}**")
    st.write(f"Estimated contribution protected: **₹{expected_saved:,.2f}**")
    st.metric("Estimated net campaign value",f"₹{net_value:,.2f}")
    st.caption("Illustrative model: sum(churn probability × annual contribution × save rate) minus targeted customers × offer cost. Replace assumptions with validated finance data.")

with tabs[4]:
    if os.path.exists(METRICS):
        st.subheader("Model comparison")
        m=pd.read_csv(METRICS); st.dataframe(m,use_container_width=True)
    st.write("Global feature importance can be added for tree models using permutation importance. This dashboard avoids presenting unverified causal explanations.")
    try:
        from sklearn.inspection import permutation_importance
        raw=pd.read_csv(data_path)
        xx=add_features(raw).drop(columns=["Exited","CustomerId","Surname"],errors="ignore")
        yy=raw["Exited"]
        sample=min(400,len(xx))
        pi=permutation_importance(model,xx.iloc[:sample],yy.iloc[:sample],n_repeats=5,random_state=42,scoring="roc_auc")
        names=xx.columns
        imp=pd.DataFrame({"Feature":names,"Importance":pi.importances_mean}).sort_values("Importance",ascending=False).head(15)
        st.plotly_chart(px.bar(imp,x="Importance",y="Feature",orientation="h",title="Permutation feature importance (sample)"),use_container_width=True)
    except Exception as e:
        st.warning(f"Feature importance unavailable: {e}")

with tabs[5]:
    st.subheader("What-if scenario simulator")
    st.write("Adjust selected customer attributes and compare the estimated risk. This is a scenario tool, not proof of causality.")
    base=scored.iloc[0]
    age2=st.slider("Scenario age",18,90,int(base["Age"]),key="sim_age")
    active2=st.selectbox("Scenario active member",[0,1],index=int(base["IsActiveMember"]),format_func=lambda v:"Yes" if v else "No",key="sim_active")
    products2=st.selectbox("Scenario number of products",[1,2,3,4],index=[1,2,3,4].index(int(base["NumOfProducts"])),key="sim_prod")
    sim=pd.DataFrame([{"CreditScore":base["CreditScore"],"Geography":base["Geography"],"Gender":base["Gender"],
        "Age":age2,"Tenure":base["Tenure"],"Balance":base["Balance"],"NumOfProducts":products2,
        "HasCrCard":base["HasCrCard"],"IsActiveMember":active2,"EstimatedSalary":base["EstimatedSalary"]}])
    before=float(model.predict_proba(add_features(sim))[:,1][0])
    st.metric("Scenario churn probability",f"{before:.1%}")
    st.caption("Change the controls to observe how the model output changes.")

st.divider()
st.caption("For educational analysis only. Use lawful, consented, quality-controlled data; validate fairness, calibration and model drift before deployment.")
