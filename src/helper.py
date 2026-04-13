"""
helper.py

Utility functions for document loading, cleaning, splitting,
and embedding model initialisation.

"""

import os
import re
from typing import List

import pandas as pd
import pytesseract
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pdf2image import convert_from_path

from config import EMBEDDING_MODEL_NAME


# Embeddings


def download_hugging_face_embeddings() -> HuggingFaceEmbeddings:
    """
    Load intfloat/multilingual-e5-large (1024-dim).

    This model natively supports English and Tamil in the same
    vector space, enabling cross-lingual retrieval without translation.
    """
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)


# Document loaders


def load_english_pdfs(path: str) -> List[Document]:
    """Load text-based English PDFs from a directory."""
    print(f"Loading English PDFs from {path} …")
    loader = DirectoryLoader(
        path, glob="*.pdf", loader_cls=PyPDFLoader, show_progress=True
    )
    docs = loader.load()
    for doc in docs:
        doc.metadata.setdefault("lang", "en")
        doc.metadata["source_type"] = "pdf"
    print(f"  Loaded {len(docs)} English PDF page(s).")
    return docs


def load_tamil_ocr_pdfs(path: str) -> List[Document]:
    """Load image-based Tamil PDFs using Tesseract OCR (lang='tam')."""
    print(f"Loading Tamil OCR PDFs from {path} …")
    docs: List[Document] = []

    for filename in os.listdir(path):
        if not filename.lower().endswith(".pdf"):
            continue
        file_path = os.path.join(path, filename)
        print(f"  Processing {filename} …")
        try:
            images = convert_from_path(file_path)
            for page_num, image in enumerate(images):
                text = pytesseract.image_to_string(image, lang="tam")
                if text.strip():
                    docs.append(Document(
                        page_content=text,
                        metadata={
                            "source"     : file_path,
                            "page"       : page_num + 1,
                            "lang"       : "ta",
                            "source_type": "pdf_ocr",
                        },
                    ))
        except Exception as exc:
            print(f"    Failed: {filename}: {exc}")

    print(f"Loaded {len(docs)} Tamil OCR page(s).")
    return docs


def load_csv_with_urls(path: str) -> List[Document]:
    """
    Load CSV files with columns: url, content (required)
    and optionally: category, title, keywords.
    """
    print(f"Loading CSVs from {path} …")
    docs: List[Document] = []

    for filename in os.listdir(path):
        if not filename.lower().endswith(".csv"):
            continue
        file_path = os.path.join(path, filename)
        print(f"  Processing {filename} …")

        try:
            df = pd.read_csv(file_path, encoding="utf-8")
            if "url" not in df.columns or "content" not in df.columns:
                print(f"    Skipping – missing 'url' or 'content' columns.")
                continue

            for idx, row in df.iterrows():
                content = str(row["content"]).strip()
                url     = str(row["url"]).strip()
                if not content or content == "nan" or not url or url == "nan":
                    continue

                has_tamil = bool(re.search(r"[\u0B80-\u0BFF]", content))
                lang      = "ta" if has_tamil else "en"

                meta = {
                    "source"     : url,
                    "source_type": "csv",
                    "lang"       : lang,
                    "csv_file"   : filename,
                }
                for col in ("category", "title", "keywords"):
                    if col in df.columns and pd.notna(row.get(col)):
                        meta[col] = str(row[col]).strip()

                docs.append(Document(page_content=content, metadata=meta))

            print(f"    Loaded {len(df)} rows.")
        except Exception as exc:
            print(f"    Error: {exc}")

    print(f"Total CSV documents: {len(docs)}")
    return docs



# Cleaning


def clean_document_content(docs: List[Document]) -> List[Document]:
    """
    Clean text while preserving Tamil Unicode.

    Removes:
    - Excessive whitespace / line breaks
    - Hyphenated line breaks
    - Inline URLs (already stored in metadata)
    - Non-Tamil/English special characters
    """
    print(f"Cleaning {len(docs)} document(s) …")
    cleaned: List[Document] = []

    for doc in docs:
        text = doc.page_content
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"(\w+)-\n(\w+)", r"\1\2", text)
        text = re.sub(r"\s{2,}", " ", text)
        text = re.sub(r"[^\w\s\u0B80-\u0BFF.,!?;:()\-\'\"\/]", "", text)
        text = text.replace("।", ".")
        # Remove inline URLs (kept in metadata)
        text = re.sub(r"https?://\S+", "", text)

        if text.strip():
            doc.page_content = text.strip()
            cleaned.append(doc)

    print(f"  {len(cleaned)} document(s) after cleaning.")
    return cleaned


def filter_to_essential_metadata(docs: List[Document]) -> List[Document]:
    """Standardise metadata schema; ensure 'source' is never null."""
    out: List[Document] = []
    for doc in docs:
        src      = doc.metadata.get("source", "") or "Unknown Source"
        src_type = doc.metadata.get("source_type", "unknown")
        lang     = doc.metadata.get("lang", "en")

        meta: dict = {"source": src, "source_type": src_type, "lang": lang}
        for key in ("category", "title", "keywords"):
            if key in doc.metadata:
                meta[key] = doc.metadata[key]

        out.append(Document(page_content=doc.page_content, metadata=meta))
    return out


# Chunking strategies


def split_docs_semantic(documents: List[Document]) -> List[Document]:
    """
    Semantic-aware chunking: three tiers based on content length.

    Short  (< 800 chars)   → keep whole  (preserves complete Q/A units)
    Medium (800-2000 chars)→ 800-char chunks, 100-char overlap
    Long   (≥ 2000 chars)  → 1000-char chunks, 150-char overlap
    """
    print(f"Splitting {len(documents)} document(s) …")

    short  = [d for d in documents if len(d.page_content) < 800]
    medium = [d for d in documents if 800 <= len(d.page_content) < 2000]
    long_  = [d for d in documents if len(d.page_content) >= 2000]

    def _splitter(size, overlap):
        return RecursiveCharacterTextSplitter(
            chunk_size=size, chunk_overlap=overlap,
            separators=["\n\n", "\n", ".", "!", "?", ";", ",", " ", ""],
        )

    medium_chunks = _splitter(800, 100).split_documents(medium) if medium else []
    long_chunks   = _splitter(1000, 150).split_documents(long_)  if long_  else []
    all_chunks    = short + medium_chunks + long_chunks

    print(
        f"  Total chunks: {len(all_chunks)}  "
        f"(short={len(short)}, medium={len(medium_chunks)}, long={len(long_chunks)})"
    )
    return all_chunks


def split_docs(documents: List[Document]) -> List[Document]:
    """Standard 500-char splitting (backward compatible)."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks   = splitter.split_documents(documents)
    print(f"Total chunks: {len(chunks)}")
    return chunks
