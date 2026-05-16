import streamlit as st
import requests

st.set_page_config(page_title="Local RAG Search Engine", page_icon="🤖", layout="centered")

st.title("🤖 Managed Local Knowledge Assistant")
st.markdown("Upload documents, isolate scopes, and manage your vector index storage dynamically.")
st.markdown("---")

FASTAPI_ASK_URL = "http://backend:8000/ask"
FASTAPI_UPLOAD_URL = "http://backend:8000/upload"
FASTAPI_FILES_URL = "http://backend:8000/files"
FASTAPI_DELETE_URL = "http://backend:8000/delete"

# ----------------------------------------------------
# SIDEBAR NAVIGATION & MANAGEMENT CONTROLS
# ----------------------------------------------------
st.sidebar.header("Document Ingestion")
uploaded_file = st.sidebar.file_uploader("Upload personal data (.txt or .pdf):", type=["txt", "pdf"])

if uploaded_file is not None:
    if st.sidebar.button("Ingest into Database", use_container_width=True):
        with st.sidebar.spinner("Processing document..."):
            try:
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                upload_response = requests.post(FASTAPI_UPLOAD_URL, files=files, timeout=120)
                if upload_response.status_code == 201:
                    st.sidebar.success(f"Success! '{uploaded_file.name}' added.")
                    st.rerun()
                else:
                    st.sidebar.error("Ingestion failed.")
            except Exception as e:
                st.sidebar.error(f"Connection failed: {str(e)}")

# Read active registry logs from the backend cluster
raw_file_list = []
try:
    files_response = requests.get(FASTAPI_FILES_URL, timeout=5)
    if files_response.status_code == 200:
        raw_file_list = files_response.json().get("files", [])
except:
    pass

# Dynamic Document Eraser Control Panel
if raw_file_list:
    st.sidebar.markdown("---")
    with st.sidebar.expander("🗑️ Manage Ingested Files"):
        st.caption("Permanently purge specific document records from your Milvus cluster:")
        for filename in raw_file_list:
            col1, col2 = st.columns([0.7, 0.3])
            col1.text(f"📄 {filename[:15]}..." if len(filename) > 18 else f"📄 {filename}")
            
            # Mount unique dynamic delete buttons using file loop hashes
            if col2.button("Wipe", key=f"del_{filename}", type="secondary", help=f"Purge {filename}"):
                with st.spinner("Purging data rows..."):
                    try:
                        del_res = requests.delete(f"{FASTAPI_DELETE_URL}?filename={filename}", timeout=30)
                        if del_res.status_code == 200:
                            st.toast(f"Wiped {filename}!", icon="🗑️")
                            st.rerun()
                        else:
                            st.error("Failed to delete.")
                    except Exception as e:
                        st.error(f"Error: {str(e)}")

st.sidebar.markdown("---")
st.sidebar.header("Engine Search Settings")
top_k = st.sidebar.slider("Number of Source Documents (Top K)", min_value=1, max_value=10, value=3)

# Build search focus scope list
available_files = ["All Documents"]
available_files.extend(raw_file_list)

selected_scope = st.sidebar.selectbox(
    "Target Document Focus Scope:",
    options=available_files
)

# ----------------------------------------------------
# MAIN RUNTIME CHAT UTILITY LAYER
# ----------------------------------------------------
st.markdown(f"Current Target Filter Scope: :blue[**{selected_scope}**]")
user_question = st.text_input("Ask a question:", placeholder="What do you want to learn from the selected context scope?")

if user_question:
    with st.spinner("🤖 Consulting specific document vectors..."):
        try:
            payload = {
                "question": user_question,
                "top_k": top_k,
                "file_filter": selected_scope
            }
            response = requests.post(FASTAPI_ASK_URL, json=payload, timeout=60)
            
            if response.status_code == 200:
                data = response.json()
                st.subheader("💡 Answer")
                st.write(data.get("answer", ""))
                st.markdown("---")
                
                st.subheader("📚 Checked Source Passages")
                sources = data.get("sources", [])
                if sources:
                    for idx, source_text in enumerate(sources, 1):
                        with st.expander(f"Verified Passage Context #{idx}"):
                            st.info(source_text)
                else:
                    st.warning("No context segments matched within this specific filter scope.")
            else:
                st.error(f"Backend reported error execution status: {response.status_code}")
        except requests.exceptions.ConnectionError:
            st.error("Could not reach FastAPI server backend gateway.")