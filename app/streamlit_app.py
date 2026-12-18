"""AI4I 2020 Predictive Maintenance app.  Run:  streamlit run app/streamlit_app.py"""
import bootstrap  # noqa: F401  (must come first: puts project root on sys.path)
import streamlit as st

import nav
from app.settings import DISCLAIMER, PAGE_ICON, PAGE_TITLE

st.set_page_config(page_title=PAGE_TITLE, page_icon=PAGE_ICON, layout="wide")

page = nav.build_navigation()
st.sidebar.info(DISCLAIMER)
page.run()
