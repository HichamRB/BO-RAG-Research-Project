from __future__ import annotations

import re
from typing import Any, Dict, List


# Example DeepSeek OCR2 format:
# <|ref|>text<|/ref|><|det|>[[130, 153, 855, 245]]<|/det|>
# Some text...
BLOCK_RE = re.compile(
    r"<\|ref\|>(?P<rtype>.*?)<\|/ref\|>\s*<\|det\|>\s*\[\[(?P<bbox>[0-9,\s]+)\]\]\s*<\|/det\|>\s*(?P<text>.*?)(?=(<\|ref\|>|$))",
    flags=re.DOTALL
)

def _parse_bbox(s: str) -> List[int]:
    nums = [int(x.strip()) for x in s.split(",") if x.strip()]
    if len(nums) != 4:
        return [0, 0, 0, 0]
    return nums

def parse_deepseek_ocr2(raw: str) -> List[Dict[str, Any]]:
    blocks: List[Dict[str, Any]] = []
    if not raw:
        return blocks

    for m in BLOCK_RE.finditer(raw):
        rtype = (m.group("rtype") or "").strip()
        bbox = _parse_bbox(m.group("bbox") or "")
        text = (m.group("text") or "").strip()

        # normalize type
        t = rtype.lower()
        if "title" in t:
            btype = "title"
        elif "sub_title" in t or "subtitle" in t:
            btype = "subtitle"
        elif "header" in t:
            btype = "header"
        elif "footer" in t:
            btype = "footer"
        elif "table" in t:
            btype = "table"
        else:
            btype = "text"

        if text:
            blocks.append({
                "type": btype,
                "ref": rtype,
                "bbox": bbox,     # [x0,y0,x1,y1] pixel coords in rendered image space
                "text": text,
            })

    return blocks