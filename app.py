from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain
import streamlit as st

loader = PyPDFLoader("ch13bio.pdf")
docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
documents = text_splitter.split_documents(docs)

db = FAISS.from_documents(documents,OllamaEmbeddings(model="nomic-embed-text"))

#Ollama : llama2 model
llm = Ollama(model="llama2")

#Design chat prompt template
prompt = ChatPromptTemplate.from_template(
    """
    Answer the following question based only on the context provided.
    Think step by step before providing a detailed answer.
    <context>
    {context}
    </context>
    Question: {input}
    """
)

#Create stuff document chain
document_chain = create_stuff_documents_chain(llm,prompt)

retriever = db.as_retriever()

#retrieval chain
retreival_chain = create_retrieval_chain(retriever,document_chain)

#streamlit framework
st.title("QnA for Biodiversity and Conservation")
input_text = st.text_input("Ask any question!!")

if input_text:
    response = retreival_chain.invoke({"input":input_text})
    st.write(response["answer"])
