
import streamlit as st
import os
import json
import getpass
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

def analyze_resume(pdf_path, job_description):
    # Load PDF
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=200)
    chunks = splitter.split_documents(documents)

    # Embeddings
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_db = Chroma.from_documents(chunks, embeddings, collection_name="resume_collection")

    # Retrieve relevant sections
    retriever = vector_db.as_retriever(search_kwargs={"k": 4})
    relevant_docs = retriever.invoke(job_description)
    context = "\n\n".join([doc.page_content for doc in relevant_docs])

    # Gemini LLM
    llm = ChatGoogleGenerativeAI(model="gemini-flash-latest", temperature=0.2)

    # Prompt
    prompt = f"""
You are an Advanced ATS Resume Screening System.\n\nResume Context:\n{context}\n\nJob Description:\n{job_description}\n\nReturn STRICT JSON with ONLY the following keys:\n{{\n    "match_percentage": number,\n    "matching_skills": [],\n    "missing_skills": [],\n    "experience_alignment": "",\n    "education_alignment": "",\n    "final_recommendation": "Shortlist / Hold / Reject"\n}}\n\nImportant: Return ONLY JSON, nothing else.\n"""

    response = llm.invoke(prompt)

    try:
        data = json.loads(response.content)
    except:
        data = {"error": "Failed to parse AI output", "raw": response.content}

    return data


st.set_page_config(layout="wide")
st.title("Advanced ATS Resume Screening System")

st.sidebar.header("Configuration")
api_key = st.sidebar.text_input("Enter your Google API Key", type="password")

if api_key:
    os.environ["GOOGLE_API_KEY"] = api_key

    uploaded_file = st.file_uploader("Upload Resume (PDF)", type="pdf")
    job_description = st.text_area("Paste Job Description Here")

    if uploaded_file and job_description:
        if st.button("Analyze Resume"):
            with st.spinner("Analyzing resume..."):
                # Save uploaded file temporarily
                with open("temp_resume.pdf", "wb") as f:
                    f.write(uploaded_file.getbuffer())

                analysis_results = analyze_resume("temp_resume.pdf", job_description)

                if "error" in analysis_results:
                    st.error(f"An error occurred: {analysis_results['raw']}")
                else:
                    st.subheader("Analysis Results:")
                    st.json(analysis_results)

                    st.write(f"**Match Percentage:** {analysis_results.get('match_percentage', 'N/A')}")
                    st.write(f"**Recommendation:** {analysis_results.get('final_recommendation', 'N/A')}")

                    st.subheader("Matching Skills:")
                    for skill in analysis_results.get('matching_skills', []):
                        st.markdown(f"- {skill}")

                    st.subheader("Missing Skills:")
                    for skill in analysis_results.get('missing_skills', []):
                        st.markdown(f"- {skill}")

                    st.subheader("Experience Alignment:")
                    st.write(analysis_results.get('experience_alignment', 'N/A'))

                    st.subheader("Education Alignment:")
                    st.write(analysis_results.get('education_alignment', 'N/A'))
else:
    st.warning("Please enter your Google API Key to proceed.")
