import pandas as pd
import streamlit as st

df = pd.read_csv("forecast_output.csv")
df['ds'] = pd.to_datetime(df['ds'])

st.set_page_config(page_title="Hospital AI Dashboard", layout="wide")

st.title("🏥 AI Hospital Overload Prediction System")

# Sidebar filter
hospital = st.sidebar.selectbox("Select Hospital", df['hospital'].unique())

filtered = df[df['hospital'] == hospital]

# KPIs
col1, col2, col3 = st.columns(3)
col1.metric("Max Patients", int(filtered['yhat'].max()))
col2.metric("Min Patients", int(filtered['yhat'].min()))
col3.metric("Avg Patients", int(filtered['yhat'].mean()))

# Graph
st.subheader("📈 Prediction Trend")
st.line_chart(filtered.set_index('ds')['yhat'])

# Alerts
st.subheader("🚨 Overload Alerts")
st.write(filtered[filtered['Status'] == "Overload"])

# Suggestions
st.subheader("💡 Recommendations")
st.write(filtered[['ds','Suggestion']])
st.metric("🚨 Total Overload Days", len(filtered[filtered['Status']=="Overload"]))