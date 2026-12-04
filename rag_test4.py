import streamlit as st
import tempfile
import json
import re
import tiktoken

from pathlib import Path
from langserve import RemoteRunnable

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader
)

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

from langchain_huggingface import (
    HuggingFaceEmbeddings
)

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document


# ==========================================
# 1. Streamlit 설정
# ==========================================

st.set_page_config(
    page_title="RAG_test",
    page_icon="🤖",
    layout="wide"
)

st.title("RAG_test")

st.caption(
    "Ollama | Hugging Face | FAISS | "
    "LangServe | Conversation History"
)


# ==========================================
# 2. Session State
# ==========================================

defaults = {
    "messages": [],
    "vectorstore": None,
    "retriever": None,
    "processComplete": False,
    "document_names": []
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# ==========================================
# 3. 토큰 길이 계산
# ==========================================

encoding = tiktoken.get_encoding("cl100k_base")

def tiktoken_len(text):

    return len(encoding.encode(text))


# ==========================================
# 4. Document Loader
# ==========================================

def get_text(uploaded_files):

    documents = []

    with tempfile.TemporaryDirectory() as folder:

        for uploaded_file in uploaded_files:

            filename = Path(uploaded_file.name).name

            path = Path(folder) / filename

            path.write_bytes(
                uploaded_file.getvalue()
            )

            if filename.lower().endswith(".pdf"):

                loader = PyPDFLoader(str(path))

            elif filename.lower().endswith(".docx"):

                loader = Docx2txtLoader(str(path))

            else:

                continue

            loaded_docs = loader.load()

            for doc in loaded_docs:

                doc.metadata["source"] = filename

            documents.extend(loaded_docs)

    return documents


# ==========================================
# 5. Text Splitter
# ==========================================

def get_text_chunks(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=100,
        length_function=tiktoken_len
    )

    prepared_docs = []

    # 질문/답변 형식은 각각 분리하여
    # 개별 질문 단위로 검색할 수 있게 설정

    for doc in documents:

        parts = re.split(
            r"(?m)(?=^\s*질문\s*:)",
            doc.page_content
        )

        for part in parts:

            if part.strip():

                prepared_docs.append(
                    Document(
                        page_content=part.strip(),
                        metadata=doc.metadata.copy()
                    )
                )

    return splitter.split_documents(
        prepared_docs
    )


# ==========================================
# 6. Hugging Face Embedding
# ==========================================

@st.cache_resource
def get_embeddings():

    return HuggingFaceEmbeddings(
        model_name="jhgan/ko-sroberta-multitask",
        model_kwargs={
            "device": "cpu"
        },
        encode_kwargs={
            "normalize_embeddings": True
        }
    )


# ==========================================
# 7. FAISS Vector Store
# ==========================================

def get_vectorstore(chunks):

    return FAISS.from_documents(
        chunks,
        get_embeddings()
    )


# ==========================================
# 8. MMR Retriever
# ==========================================

def get_retriever(vectorstore):

    return vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 3,
            "fetch_k": 10
        }
    )


# ==========================================
# 9. 관련 문서 검색
# ==========================================

def retrieve_documents(question, threshold):

    vectorstore = st.session_state.vectorstore

    if vectorstore is None:
        return [], None

    results = vectorstore.similarity_search_with_score(
        question,
        k=10
    )

    if not results:
        return [], None

    # 정규화된 벡터의 L2 거리 -> Cosine Similarity

    scores = [
        (doc, 1 - float(distance) / 2)
        for doc, distance in results
    ]

    best_score = max(
        score for _, score in scores
    )

    if best_score < threshold:
        return [], best_score

    relevant_contents = {
        doc.page_content
        for doc, score in scores
        if score >= threshold
    }

    retrieved = st.session_state.retriever.invoke(
        question
    )

    docs = [
        doc for doc in retrieved
        if doc.page_content in relevant_contents
    ]

    if not docs:

        docs = [
            doc for doc, score in scores
            if score >= threshold
        ][:3]

    return docs, best_score


# ==========================================
# 10. Conversation History
# ==========================================

def get_history():

    return [
        {
            "role": message["role"],
            "content": message["content"]
        }
        for message in st.session_state.messages
    ][-6:]


# ==========================================
# 11. 질문 유형 확인
# ==========================================

def is_followup(question):

    keywords = [
        "위 답변",
        "위의 답변",
        "위 내용",
        "이전 내용",
        "이전 답변",
        "방금",
        "그 답변",
        "영어로",
        "번역",
        "다시 설명",
        "요약"
    ]

    return any(
        word in question
        for word in keywords
    )


def is_contact_question(question):

    keywords = [
        "연락처",
        "전화번호",
        "전화 번호",
        "휴대전화",
        "휴대폰",
        "핸드폰",
        "이메일",
        "메일 주소"
    ]

    return any(
        word in question
        for word in keywords
    )


def is_personal_question(question):

    keywords = [
        "이용수",
        "내 이름",
        "내이름",
        "내 전공",
        "내 나이",
        "내 학교",
        "내 연구",
        "내 관심",
        "내가 다니",
        "나는 어디",
        "내 거주",
        "내 학년"
    ]

    return any(
        word in question
        for word in keywords
    )


# ==========================================
# 12. LangServe RemoteRunnable
# ==========================================

def remote_call(endpoint, payload, url, password):

    remote = RemoteRunnable(
        url.rstrip("/") + endpoint,
        auth=("rag", password),
        headers={
            "ngrok-skip-browser-warning": "true"
        },
        timeout=300
    )

    return remote.invoke(payload)


# ==========================================
# 13. Sidebar
# ==========================================


# 서버 설정 (화면에 표시하지 않음)

server_url = st.secrets["SERVER_URL"]
password = st.secrets["RAG_DEMO_PASSWORD"]

threshold = 0.35
mode = "자동"

use_base_for_general = True
use_base_for_rag = False


# Sidebar

with st.sidebar:

    st.header("문서 등록")

    uploaded_files = st.file_uploader(
        "PDF 또는 DOCX 파일",
        type=["pdf", "docx"],
        accept_multiple_files=True
    )

    if st.button("Process", use_container_width=True):

        if not uploaded_files:

            st.warning("문서를 업로드하세요.")

        else:

            try:

                with st.spinner("문서 처리 중..."):

                    docs = get_text(uploaded_files)

                    chunks = get_text_chunks(docs)

                    if not chunks:
                        raise ValueError("빈 문서입니다.")

                    vectorstore = get_vectorstore(chunks)

                    st.session_state.vectorstore = (
                        vectorstore
                    )

                    st.session_state.retriever = (
                        get_retriever(vectorstore)
                    )

                    st.session_state.processComplete = True

                    st.session_state.document_names = [
                        file.name
                        for file in uploaded_files
                    ]

                st.success("문서 등록 완료")

            except Exception as e:

                st.error(str(e))

    if st.session_state.processComplete:

        st.success("RAG 활성화")

        for name in st.session_state.document_names:

            st.caption(name)

    st.divider()

    st.header("Conversation History")

    questions = [
        message["content"]
        for message in st.session_state.messages
        if message["role"] == "user"
    ]

    st.caption(f"전체 질문: {len(questions)}개")

    if not questions:

        st.caption("대화 기록이 없습니다.")

    else:

        for index, question in enumerate(questions, 1):

            st.write(f"{index}. {question}")

    if st.button(
        "대화 기록 초기화",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.rerun()

    st.download_button(
        "대화 기록 다운로드",
        data=json.dumps(
            st.session_state.messages,
            ensure_ascii=False,
            indent=2
        ),
        file_name="chat_history.json",
        mime="application/json",
        use_container_width=True
    )


# 이전 대화 기록 출력

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("route"):

            st.caption(message["route"])


# ==========================================
# 15. 사용자 질문
# ==========================================

question = st.chat_input(
    "질문을 입력하세요."
)

if question:

    if not password:

        st.error("서버 비밀번호를 입력하세요.")

        st.stop()

    history = get_history()

    followup = is_followup(question)

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):

        st.markdown(question)

    with st.chat_message("assistant"):

        try:

            with st.spinner("답변 생성 중..."):

                docs = []

                score = None

                route = ""

                payload = {
                    "question": question,
                    "history": history,
                    "followup": followup
                }

                selected_mode = mode


                # 질문 유형 자동 분류

                if mode == "자동":

                    if followup and history:

                        selected_mode = "일반 대화"

                    elif is_contact_question(question):

                        selected_mode = "RAG"

                    elif is_personal_question(question):

                        selected_mode = "PEFT 모델"

                    else:

                        docs, score = retrieve_documents(
                            question,
                            threshold
                        )

                        if docs:

                            selected_mode = "RAG"

                        else:

                            selected_mode = "일반 대화"


                # RAG 기반 질의응답

                if selected_mode == "RAG":

                    if not docs:

                        docs, score = retrieve_documents(
                            question,
                            threshold
                        )

                    if not docs:

                        answer = (
                            "참고 문서에서 관련 정보를 "
                            "찾지 못했습니다."
                        )

                        route = "RAG | 관련 문서 없음"

                    else:

                        context = "\n\n".join(
                            doc.page_content
                            for doc in docs
                        )

                        payload["context"] = context

                        payload["model_type"] = (
                            "general"
                            if use_base_for_rag
                            else "custom"
                        )

                        answer = remote_call(
                            "/rag/",
                            payload,
                            server_url,
                            password
                        )

                        route = (
                            "RAG | "
                            + payload["model_type"]
                        )


                # PEFT 맞춤형 모델

                elif selected_mode == "PEFT 모델":

                    payload["model_type"] = "custom"

                    answer = remote_call(
                        "/llm/",
                        payload,
                        server_url,
                        password
                    )

                    route = "PEFT | llama3-custom"


                # 일반 지식 및 History 처리

                else:

                    payload["model_type"] = (
                        "general"
                        if use_base_for_general
                        else "custom"
                    )

                    answer = remote_call(
                        "/llm/",
                        payload,
                        server_url,
                        password
                    )

                    route = (
                        "History / 일반 LLM | "
                        + payload["model_type"]
                    )


            # 답변 출력

            st.markdown(answer)

            st.caption(route)

            if score is not None:

                st.caption(
                    f"문서 검색 유사도: {score:.3f}"
                )


            # 참고 문서 출력

            if docs:

                with st.expander("참고 문서 확인"):

                    for doc in docs:

                        st.write(
                            "출처:",
                            doc.metadata.get(
                                "source", "Unknown"
                            )
                        )

                        st.write(doc.page_content)

                        st.divider()


            # 이전 대화 기록 확인

            with st.expander("서버에 전달된 이전 대화"):

                st.json(history)


            # 답변 History 저장

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "route": route
            })

        except Exception as e:

            st.error(
                f"서버 연결 또는 추론 오류: {e}"
            )
