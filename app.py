from fastapi import FastAPI, UploadFile, File, Form, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os
import uuid
import asyncio
from typing import Optional, Dict

from dotenv import load_dotenv
load_dotenv()

# LangChain / loaders / splitters
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Converters for md -> txt
import markdown as md
from bs4 import BeautifulSoup

# Embeddings / Vector store
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

# LLM and prompt for generation
from langchain import hub
from langchain_openai import ChatOpenAI

# Optional: py-zerox for PDF preprocessing (fallback to pypdf if unavailable)
try:
    from pyzerox import zerox  # type: ignore
except Exception:
    zerox = None  # type: ignore

# Fallback PDF text extraction
try:
    from pypdf import PdfReader
except Exception:
    PdfReader = None  # type: ignore

# 안전한 bytes 직렬화를 위해 FastAPI의 기본 인코더를 재정의
import base64
from fastapi.encoders import ENCODERS_BY_TYPE
ENCODERS_BY_TYPE[bytes] = lambda o: base64.b64encode(o).decode("ascii")

from fastapi.exceptions import RequestValidationError
from starlette.requests import Request

app = FastAPI(title="RAG FastAPI Service")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Storage paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOC_DIR = os.path.join(BASE_DIR, "documents")
PERSIST_BASE = os.path.join(BASE_DIR, "chroma_collections")
os.makedirs(DOC_DIR, exist_ok=True)
os.makedirs(PERSIST_BASE, exist_ok=True)

# Simple in-memory state for current collection
state: Dict[str, Optional[str]] = {"current_collection": None}

# Shared models
class PostBody(BaseModel):
    message: str
    collection: Optional[str] = None
    k: int = 3
    prompt: Optional[str] = None  # 사용자 지정 프롬프트


# RequestValidationError에 대한 커스텀 핸들러: bytes가 포함되어도 안전하게 응답
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    errors = exc.errors()
    safe_errors = []
    for e in errors:
        try:
            item = dict(e)
            ctx = item.get("ctx")
            if isinstance(ctx, dict):
                for k, v in list(ctx.items()):
                    if isinstance(v, (bytes, bytearray)):
                        ctx[k] = f"<{len(v)} bytes>"
                item["ctx"] = ctx
            safe_errors.append(item)
        except Exception:
            safe_errors.append({"msg": str(e)})
    return JSONResponse(status_code=422, content={"detail": safe_errors})


def get_collection_paths(collection_name: str) -> Dict[str, str]:
    persist_directory = os.path.join(PERSIST_BASE, collection_name)
    return {"persist_directory": persist_directory}


def load_vector_store(collection_name: str) -> Chroma:
    paths = get_collection_paths(collection_name)
    embeddings = OpenAIEmbeddings(model='text-embedding-3-large')
    vector_store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=paths["persist_directory"],
    )
    return vector_store


def build_retriever(collection_name: str, k: int = 3):
    vs = load_vector_store(collection_name)
    return vs.as_retriever(search_kwargs={"k": k})


async def preprocess_pdf_to_text(pdf_path: str, output_stem: str) -> str:
    """
    Try py-zerox to convert PDF to markdown -> txt if available; otherwise
    fallback to extracting plain text via pypdf.
    Returns the path to the generated .txt file.
    """
    txt_path = os.path.join(DOC_DIR, f"{output_stem}.txt")

    # Attempt zerox path if available
    if zerox is not None:
        # Configure Azure OpenAI via env if present
        os.environ["AZURE_API_KEY"] = os.getenv("AZURE_OPENAI_API_KEY", "")
        os.environ["AZURE_API_BASE"] = os.getenv("AZURE_OPENAI_ENDPOINT", "")
        os.environ["AZURE_API_VERSION"] = os.getenv("AZURE_OPENAI_API_VERSION", "2024-08-01-preview")

        model = os.getenv("ZER0X_VISION_MODEL", "azure/gpt-4o-2024-11-20")

        async def run_zerox():
            result = await zerox(  # type: ignore
                file_path=pdf_path,
                model=model,
                output_dir=DOC_DIR,
                custom_system_prompt=None,
                select_pages=None,
            )
            return result

        try:
            await run_zerox()
            md_path = os.path.join(DOC_DIR, f"{output_stem}.md")
            if os.path.exists(md_path):
                # Convert markdown -> plain text
                with open(md_path, 'r', encoding='utf-8') as md_file:
                    md_content = md_file.read()
                html_content = md.markdown(md_content)
                soup = BeautifulSoup(html_content, 'html.parser')
                text_content = soup.get_text()
                with open(txt_path, 'w', encoding='utf-8') as txt_file:
                    txt_file.write(text_content)
                return txt_path
        except Exception:
            # Fall through to pypdf path on any zerox failure
            pass

    # Fallback: pypdf plain text extraction
    if PdfReader is None:
        raise HTTPException(status_code=500, detail="pypdf not installed; cannot extract text from PDF without py-zerox.")

    reader = PdfReader(pdf_path)
    texts = []
    for page in reader.pages:
        try:
            texts.append(page.extract_text() or "")
        except Exception:
            texts.append("")
    with open(txt_path, 'w', encoding='utf-8') as txt_file:
        txt_file.write("\n\n".join(texts))
    return txt_path


def _join_context_docs(docs) -> str:
    try:
        return "\n\n".join(getattr(d, "page_content", str(d)) for d in (docs or []))
    except Exception:
        return ""


# Build generation chain (rag prompt + llm)
# 기존 hub 프롬프트는 유지하되, 사용자 지정 프롬프트가 들어오면 이를 우선 사용
prompt = hub.pull("rlm/rag-prompt")
llm = ChatOpenAI(model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o"))


def generate_answer(collection_name: str, query: str, k: int = 3, user_prompt: Optional[str] = None) -> str:
    retriever = build_retriever(collection_name, k)
    context_docs = retriever.invoke(query)
    context_text = _join_context_docs(context_docs)

    default_template = os.getenv(
        "DEFAULT_PROMPT",
        "당신은 교수님 대신 학생들의 질문에 답하는 조교입니다."
        "업로도된 문서들을 기반으로 학생들의 질문에 적절하게 답변하세요."
        "다음 컨텍스트를 참고해 질문에 답하세요.\n\n컨텍스트:\n{context}\n\n질문:\n{question}\n\n답변:"
    )

    if user_prompt:
        if ("{context}" in user_prompt) or ("{question}" in user_prompt):
            final_prompt = user_prompt.format(context=context_text, question=query)
        else:
            final_prompt = f"{user_prompt}\n\n컨텍스트:\n{context_text}\n\n질문:\n{query}\n\n답변:"
    else:
        final_prompt = default_template.format(context=context_text, question=query)

    ai_msg = llm.invoke(final_prompt)
    return getattr(ai_msg, "content", str(ai_msg))


@app.get("/health")
def health():
    return {"status": "ok"}


# 누락된 유틸 함수들 구현: 텍스트 분할 및 Chroma 인덱싱
async def split_text_to_documents(txt_path: str):
    def _run():
        loader = TextLoader(txt_path, encoding='utf-8')
        docs = loader.load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=200)
        return splitter.split_documents(docs)
    return await asyncio.to_thread(_run)


async def index_documents_into_chroma(documents, collection_name: str):
    def _run():
        paths = get_collection_paths(collection_name)
        os.makedirs(paths["persist_directory"], exist_ok=True)
        embeddings = OpenAIEmbeddings(model='text-embedding-3-large')
        store = Chroma(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory=paths["persist_directory"],
        )
        store.add_documents(documents)
        # 최신 langchain-chroma는 persist가 자동이지만, 안전하게 디스크를 보장
        try:
            store.persist()  # type: ignore[attr-defined]
        except Exception:
            pass
    await asyncio.to_thread(_run)


@app.post("/upload_pdf")
async def upload_pdf(file: UploadFile = File(...), collection: Optional[str] = Form(None)):
    try:
        collection_name = collection or f"collection_{uuid.uuid4().hex[:8]}"
        upload_path = os.path.join(DOC_DIR, file.filename)
        with open(upload_path, 'wb') as f:
            f.write(await file.read())

        stem = os.path.splitext(os.path.basename(upload_path))[0]
        txt_path = await preprocess_pdf_to_text(upload_path, stem)
        documents = await split_text_to_documents(txt_path)
        await index_documents_into_chroma(documents, collection_name)

        state["current_collection"] = collection_name
        return JSONResponse({"status": "ok", "collection": collection_name, "chunks": len(documents)})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/post")
async def post_message(body: PostBody):
    collection_name = body.collection or state.get("current_collection")
    if not collection_name:
        raise HTTPException(status_code=400, detail="No collection available. Upload a PDF first or specify collection.")
    try:
        content = await asyncio.to_thread(generate_answer, collection_name, body.message, body.k, body.prompt)
        return JSONResponse({"answer": content})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_json()
            message: str = data.get("message", "")
            collection: Optional[str] = data.get("collection")
            k: int = int(data.get("k", 3))
            user_prompt: Optional[str] = data.get("prompt")

            collection_name = collection or state.get("current_collection")
            if not collection_name:
                await websocket.send_json({"error": "No collection available. Upload a PDF first or specify collection."})
                continue
            try:
                content = await asyncio.to_thread(generate_answer, collection_name, message, k, user_prompt)
                await websocket.send_json({"answer": content})
            except Exception as e:
                await websocket.send_json({"error": str(e)})
    except WebSocketDisconnect:
        return