import os
import streamlit as st
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings, ChatNVIDIA
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain

from dotenv import load_dotenv
load_dotenv()
os.environ['NVIDIA_API_KEY'] = os.getenv('NVIDIA_API_KEY')
llm = ChatNVIDIA(model="openai/gpt-oss-120b")

def vector_store():
    if "vectors" not in st.session_state:
        st.session_state.embeddings = NVIDIAEmbeddings()
        st.session_state.loader = PyPDFDirectoryLoader("./us_census")
        st.session_state.docs = st.session_state.loader.load()
        st.session_state.text_splitter = RecursiveCharacterTextSplitter(chunk_size=500,chunk_overlap=50)
        st.session_state.final_docs = st.session_state.text_splitter.split_documents(st.session_state.docs[:50])
        st.session_state.vectors = FAISS.from_documents(st.session_state.final_docs,st.session_state.embeddings)

# Stream lit UI
st.title("RAG Application using NVIDIA NIM")

if st.button("Vector Embeddings"):
    vector_store()
    st.write("Vector DB is created using Nvidia Embeddings")

input = st.text_input("Enter the question from document")

prompt = ChatPromptTemplate.from_template(
    """
    provide the answer for the question asked only using the context provided from documents.
    <context>
    {context}
    <context>
    Question:{input}
    """
)

if input:
    document_chain = create_stuff_documents_chain(llm,prompt)
    retriver = st.session_state.vectors.as_retriever()
    retriver_chain = create_retrieval_chain(retriver,document_chain)
    response = retriver_chain.invoke({"input":input})
    st.write(response['answer'])

    with st.expander("Document similarity search"):
        for i,doc in enumerate(response['context']):
            st.write(doc.page_content)
            st.write('-------------------')


