import streamlit as st
from chatbot import generate_answer
import traceback
import pandas as pd
st.set_page_config(page_title="OEM Admin Chatbot", layout="wide")
st.title("Ticketing System Chatbot")
with st.form("form"):
   query = st.text_input("Ask a question:")
   btn = st.form_submit_button("Submit")
if btn and query:
   try:
       with st.spinner("Analyzing..."):
           answer = generate_answer(query)
       st.subheader("AI Response")
       # DataFrame handling
       if isinstance(answer, pd.DataFrame):
           st.dataframe(answer)
       else:
           st.write(answer)
   except Exception as e:
       st.error("An error occurred.")
       st.code(traceback.format_exc(), language="text")