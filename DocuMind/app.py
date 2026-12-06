import streamlit as st
import os
from typing import List
from dotenv import load_dotenv

from src.processor import process_document
from src.vector_store import VectorStore
from src.llm_client import LLMClient
from src.agent import DocuMindAgent
from src.database import ChatDatabase

# Configuration
load_dotenv()
st.set_page_config(page_title="DocuMind | Intelligent Assistant", layout="centered")

# Load CSS
with open("styles.css", "r") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Session State Initialization
if 'agent' not in st.session_state:
    llm_client = LLMClient()
    vector_store = VectorStore()
    agent = DocuMindAgent(llm_client, vector_store)
    db = ChatDatabase()
    st.session_state['agent'] = agent
    st.session_state['db'] = db
    st.session_state['processed_files'] = set()
    st.session_state['chat_history'] = []

# Sidebar - Document Management
with st.sidebar:
    st.title("DocuMind")
    st.subheader("Library")
    uploaded_files = st.file_uploader("Upload Documents", type=['pdf', 'txt'], accept_multiple_files=True)

    if uploaded_files:
        if st.button("Process Files"):
            with st.spinner("Processing..."):
                temp_paths = []
                for uploaded_file in uploaded_files:
                    file_name = uploaded_file.name
                    if file_name in st.session_state['processed_files']:
                        continue

                    # Store file in data/documents/
                    path = os.path.join("data", "documents", file_name)
                    with open(path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    temp_paths.append(path)

                # Process and index
                chunks = process_document(temp_paths)
                st.session_state['agent'].vector_store.add_documents(chunks)

                # Mark as processed
                for path in temp_paths:
                    st.session_state['processed_files'].add(os.path.basename(path))

            st.success("Processing complete.")
            st.rerun()

    st.divider()
    st.markdown("### **Quick Actions**")
    action_type = st.selectbox("Action", ["Summarize", "Extract Entities", "Compare Documents"])
    if st.button("Perform Action"):
        with st.spinner("Executing..."):
            query = ""
            if action_type == "Summarize":
                query = "Summarize the main points of the documents."
            elif action_type == "Extract Entities":
                query = "Extract key entities, dates, and figures."
            elif action_type == "Compare Documents":
                query = "Compare the documents."

            response = st.session_state['agent'].handle_request(query)
            st.info(response)

# Main Chat Interface
st.title("DocuMind")
st.caption("AI-Powered Intelligent Document Assistant")

# Display chat history
if st.session_state['chat_history']:
    for message in st.session_state['chat_history']:
        with st.chat_message(message['role']):
            st.markdown(message['content'])

# Chat Input
if prompt := st.chat_input("How can I help you with the documents?"):
    # Add user message to state
    st.session_state['chat_history'].append({'role': 'user', 'content': prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Get agent response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = st.session_state['agent'].handle_request(prompt)
            st.markdown(response)

            # Save to history
            st.session_state['chat_history'].append({'role': 'assistant', 'content': response})

            # Save to DB
            conv_id = 1 # Default for demo
            st.session_state['db'].add_message(conv_id, 'user', prompt)
            st.session_state['db'].add_message(conv_id, 'assistant', response)
