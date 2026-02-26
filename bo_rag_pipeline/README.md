# BO RAG Pipeline (OCR)

This module converts scanned BO PDFs into structured OCR output using DeepSeek OCR2 via vLLM.

## Output format
- One output file per PDF: `*.pages.jsonl`
- Each line = one page JSON record (easy to stream, parallelize, and chunk later across pages)

## Run
1) Start vLLM:
   vllm serve deepseek-ai/DeepSeek-OCR-2 --port 8000 --dtype bfloat16

2) Run OCR:
   bo-rag ocr --input-dir .../raw_pdfs/fr --output-dir .../ocr_pages/fr --vllm-url http://localhost:8000/v1 --model deepseek-ai/DeepSeek-OCR-2

## Notes
- Hybrid mode: if a page has embedded digital text with enough characters, we store it and skip OCR.
- Otherwise we render the page to an image, preprocess (denoise/threshold), then OCR via vLLM.
- Chunking is intentionally NOT done here. You will do chunking later (and can merge page21+page22).