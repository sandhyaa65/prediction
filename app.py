import streamlit as st

pages = st.navigation([
    st.Page("predict_page.py", title="Customer Churn Prediction", default=True),
    st.Page("model_builder_page.py", title="Model Builder"),
])
pages.run()
