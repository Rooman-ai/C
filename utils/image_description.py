from langchain_openai import AzureChatOpenAI
import base64, os
from dotenv import load_dotenv
from langchain.schema import HumanMessage, SystemMessage
from langchain.docstore.document import Document

load_dotenv()

def describe_images_with_llm(image_data_list):
  
    llm = AzureChatOpenAI(
        azure_deployment=os.getenv("DEPLOYMENT_NAME"),
        temperature=0
    )

    results = []

    for image_bytes, metadata in image_data_list:
  
        b64_image = base64.b64encode(image_bytes).decode("utf-8")

       
        messages = [
            SystemMessage(content="You are an assistant that accurately describes images."),
            HumanMessage(content=[
                {"type": "text", "text": "Please describe this image briefly and clearly."},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_image}"}}
            ])
        ]

      
        response = llm.invoke(messages)

      
        image_doc = Document(
            page_content=response.content,
            metadata=metadata
        )

        results.append(image_doc)

    return results
