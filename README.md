# BO RAG Research Project

Research pipeline for building an intelligent Retrieval-Augmented Generation (RAG) system over large-scale historical PDF corpora (1912–2026).

This project includes:

- 📥 Dataset acquisition
- 🧾 OCR + structured layout extraction
- 📊 Quality validation and reporting
- 🧠 Foundation for advanced RAG architecture

---

# 📁 Project Structure


my_rag_project/
│
├── bo_dataset_builder/ # PDF scraping & dataset preparation
├── bo_rag_pipeline/ # OCR + structured page extraction
├── dataset/ # (ignored in git) raw & processed data
└── README.md

---

# 1️⃣ Dataset Builder

Located in:


bo_dataset_builder/


Responsible for:
- Downloading official PDF documents
- Profiling PDFs
- Generating metadata and statistics

---

# 2️⃣ OCR & Processing Pipeline

Located in:


bo_rag_pipeline/


Features:

- Hybrid extraction:
  - Embedded digital text
  - DeepSeek OCR2 (via vLLM)
- Page-level structured JSONL output
- Streaming-safe resume logic
- Validation and reporting tools
- CSV quality metrics

---

# OCR Output Format

Each processed PDF generates:


*.pages.jsonl


Each line represents one page:

```json
{
  "doc_id": "...",
  "page_index": 0,
  "source": "embedded_text | deepseek_ocr2_vllm",
  "blocks": [...],
  "reading_order": [...]
}
🧪 Validation & Reporting

The pipeline includes:

Failure detection

Resume-safe processing

CSV quality reports

Worst-document ranking

Designed for large-scale historical corpora reliability analysis.

⚙️ Installation (Processing Pipeline)
cd bo_rag_pipeline
python -m venv .venv
.venv\Scripts\activate  # Windows
pip install -U pip
pip install -e .
🚀 Running OCR
bo-rag ocr \
  --input-dir dataset/bo_corpus_v1/raw_pdfs/fr \
  --output-dir dataset/bo_corpus_v1/ocr_pages/fr \
  --workers 2
📌 Research Context

This repository supports a PhD research project focused on:

Multi-stage Retrieval-Augmented Generation systems

Structured document canonicalization

Reliability evaluation of large-scale OCR pipelines

Knowledge-aware document indexing

⚠️ Notes

The dataset/ folder is excluded from version control.
Only code and pipeline logic are stored in Git.

License

Research and academic use.


---