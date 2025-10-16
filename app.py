import streamlit as st
from utils.file_processing import process_file
from utils.llm_utils import build_qa_chain
from utils.image_description import describe_images_with_llm

st.set_page_config(page_title="Document Q&A Chatbot", layout="wide")

st.title("Document Q&A Chatbot")

uploaded_file = st.file_uploader("Upload your PDF or DOCX file", type=["pdf", "docx"])

if uploaded_file is not None:
    if "processed_file_name" not in st.session_state or st.session_state["processed_file_name"] != uploaded_file.name:
        with st.spinner("Processing file..."):
            text, image_bytes_list = process_file(uploaded_file)
            image_descriptions = describe_images_with_llm(image_bytes_list)
            qa_chain = build_qa_chain(text, image_descriptions, uploaded_file)

         
            st.session_state["text"] = text
            st.session_state["images"] = image_descriptions
            st.session_state["qa_chain"] = qa_chain
            st.session_state["processed_file_name"] = uploaded_file.name
            st.session_state["processed"] = True
        st.success("File processed and indexed!")

    query = st.text_input("Ask a question related to your document:")

    if query:
        with st.spinner("Thinking..."):
             answer = st.session_state["qa_chain"].invoke({"query": query})
             answer = answer.get("result", answer)
        st.write("Answer:")
        st.write(answer)
