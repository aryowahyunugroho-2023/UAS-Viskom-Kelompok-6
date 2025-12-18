import os
import streamlit as st

# ------------------
# Page Configuration
# ------------------
st.set_page_config(
    page_title="aView - Automated Interview Analyzer",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': 'https://www.example.com/help',
        'Report a bug': "https://www.example.com/bug",
        'About': "# This is an automated interview analysis tool."
    }
)

# ----------------
# Navigation Setup
# ----------------
home_page = st.Page("pages/home.py", title="Home", icon=":material/home:")
about_page = st.Page("pages/about.py", title="About", icon=":material/info:")

pg = st.navigation([home_page, about_page])
pg.run()
