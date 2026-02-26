#!/usr/bin/env bash
set -euo pipefail

INPUT_DIR="${1:?raw_pdfs/fr root required}"
OUTPUT_DIR="${2:?ocr_pages/fr root required}"
FAILED_LIST="${3:?failed_list.txt required}"
VLLM_URL="${4:-http://localhost:8000/v1}"
MODEL="${5:-deepseek-ai/DeepSeek-OCR-2}"
DPI="${6:-300}"

while IFS= read -r PDF; do
  [[ -z "$PDF" ]] && continue
  echo "=== Reprocessing: $PDF"

  # We run the CLI on the full tree, BUT with --force and a narrowed input by using a temp folder would be complicated.
  # So instead, we call a python one-off to process exactly one pdf.
  python - <<PY
from pathlib import Path
from bo_rag.pipeline.run_ocr import _process_one_pdf, JobConfig, map_output_path
input_root = Path(r"$INPUT_DIR").resolve()
output_root = Path(r"$OUTPUT_DIR").resolve()
pdf = Path(r"$PDF").resolve()
cfg = JobConfig(vllm_url=r"$VLLM_URL", model=r"$MODEL", dpi=int("$DPI"), force=True)
out = map_output_path(input_root, output_root, pdf)
print("OUT:", out)
print(_process_one_pdf((pdf, out, cfg)))
PY

done < "$FAILED_LIST"

echo "Done."