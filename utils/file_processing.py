import fitz
from docx import Document as DocxDocument
from langchain.docstore.document import Document

def extract_from_pdf(file):
    doc = fitz.open(stream=file.read(), filetype="pdf")
    documents = []
    images = []
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text("text")
        documents.append(Document(page_content=text, metadata={"page": page_num, "type": "text"}))

        for img in page.get_images():
            xref = img[0]
            base_image = doc.extract_image(xref)
            images.append((base_image["image"], {"page": page_num, "type": "image"}))

    doc.close()
    return documents, images

def extract_from_docx(file):
    doc = DocxDocument(file)
    documents = []
    images = []
    
    
    for i, para in enumerate(doc.paragraphs, start=1):
        text = para.text.strip()
        if text:
            documents.append(
                Document(
                    page_content=text,
                    metadata={"paragraph": i, "type": "text"}
                )
            )

  
    for i, rel in enumerate(doc.part.rels.values(), start=1):
        if "image" in rel.target_ref:
            images.append(
                (rel.target_part.blob, {"image_index": i, "type": "image"})
            )

    return documents, images

def process_file(uploaded_file):
    if uploaded_file.name.endswith(".pdf"):
        return extract_from_pdf(uploaded_file)
    else:
        return extract_from_docx(uploaded_file)

