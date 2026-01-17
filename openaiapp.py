import streamlit as st
import openai
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

import os
from dotenv import load_dotenv
load_dotenv()

os.environ['LANGCHAIN_API_KEY'] = os.getenv('LANGCHAIN_API_KEY')
os.environ["LANGCHAIN_TRACING_V2"] = 'true'
os.environ["LANGCHAIN_PROJECT"] = "Simple Q&A Chatbot with OpenAI"

prompt = ChatPromptTemplate.from_messages(
    [
        ("system","You are a helpful massistant . Please  repsonse to the user queries"),
        ("user","Question:{question}")
    ]
)

def gen_resp(question, api_key, model ,temperature, max_tokens):
    # openai.api_key = api_key
    # llm = ChatOpenAI(model= engine)
    llm = ChatOpenAI(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        openai_api_key=api_key
    )
    out_parser = StrOutputParser()
    chain = prompt|llm|out_parser
    answer = chain.invoke({'question':question})
    return answer

st.title("Enhanced Q&A Chatbot With OpenAI")

st.sidebar.title("Settings")
api_key = st.sidebar.text_input("Enter your OpenAI API KEY:", type='password')

engine = st.sidebar.selectbox("Select Open AI model",["gpt-4o","gpt-4-turbo","gpt-4"])

temperature = st.sidebar.slider("Temperature", min_value=0.0, max_value=1.0, value=0.7)
max_tokens =  st.sidebar.slider("Max Tokens", min_value=50, max_value=300, value=150)

st.write('Go ahead and ask any question😁')
user_input = st.text_input("You:")

if user_input and api_key:
    resp = gen_resp(user_input,api_key, engine, temperature, max_tokens)
    st.write(resp)
elif user_input:
    st.warning("Please Enter the OpenAI API KEY in the sidebar")
else:
    st.write("Please provide the user input")
