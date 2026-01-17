import streamlit as st
import os
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.llms import Ollama

from dotenv import load_dotenv
load_dotenv()

os.environ['LANGCHAIN_API_KEY'] = os.getenv('LANGCHAIN_API_KEY')
os.environ['LANGCHAIN_TRACING_V2'] = 'true'
os.environ['LANGCHAIN_PROJECT'] = 'Simple Q&A Chatbot with Ollama'

prompt = ChatPromptTemplate.from_messages(
 [
    ("system","You are a helpful massistant . Please  repsonse to the user queries"), 
    ("user","Question:{question}")
 ]   
)

def gen_resp(question, model, temperature, max_tokens):
    llm = Ollama(
        model = model,
        temperature = temperature,
        num_predict = max_tokens
      )
    out_parser = StrOutputParser()
    chain = prompt|llm| out_parser
    answer = chain.invoke({'question':question})
    return answer

st.title("Enhanced Q&A with OLLAMA")

model_name = st.sidebar.selectbox("Select Open Source Model",['gemma3:1b'])

temperature = st.sidebar.slider("Temperature",min_value=0.0,max_value=1.0,value=0.7)
max_tokens = st.sidebar.slider("Max Tokens", min_value=50, max_value=600, value=150)

st.write('Go ahead and ask anything😼')
user_input = st.text_input("You:")

if user_input:
    resp = gen_resp(user_input,model_name,temperature,max_tokens)
    st.write(resp)
else:
    st.write("Please provide the user input")