from langchain_openai import AzureChatOpenAI
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.embeddings import AzureOpenAIEmbeddings
from langchain.chains import RetrievalQA
from langchain.docstore.document import Document
from dotenv import load_dotenv
from langchain.prompts import PromptTemplate
import os

load_dotenv()

deployment = os.getenv("DEPLOYMENT_NAME")

def build_qa_chain(text, image_descriptions,uploaded_file):
    splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
    final_text_docs = []
    if uploaded_file.name.endswith(".pdf"):
        for doc in text:
            
            if len(doc.page_content) > 1200:  
                chunks = splitter.split_text(doc.page_content)
                for chunk in chunks:
                    final_text_docs.append(
                        Document(
                            page_content=chunk,
                            metadata=doc.metadata
                        )
                    )
            else:
                
                final_text_docs.append(doc)
    else:
        final_text_docs = text
    
    all_docs = final_text_docs + image_descriptions
    embeddings= AzureOpenAIEmbeddings(
    azure_deployment=os.getenv("deployment"),chunk_size=512)
    vectorstore = FAISS.from_documents(all_docs, embeddings)

    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 25})

    llm = AzureChatOpenAI(
        azure_deployment=deployment,
    temperature=0
    )
    


    custom_prompt = PromptTemplate(
    input_variables=["context", "question"],
    template ="""
You are an expert document assistant.

Use the information from the provided document to answer the user's question.
If the answer is not directly stated but can be **reasonably inferred or related** from the context, provide the best possible answer based on the given information.
If the user query is totally unrelated to the document, respond with "I don't know."
"

Be accurate, and clear.

Document content:
{context}

Question:
{question}

Answer:
"""


    )


    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": custom_prompt}
    )
    return qa_chain
