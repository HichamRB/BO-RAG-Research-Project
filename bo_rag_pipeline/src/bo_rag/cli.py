from pathlib import Path
import typer
from rich import print as rprint

from bo_rag.pipeline.run_ocr import run_ocr_over_tree

app = typer.Typer(help="BO RAG pipeline tools")

@app.command("ocr")
def ocr(
    input_dir: Path = typer.Option(..., help="Root folder containing PDFs (e.g., raw_pdfs/fr)"),
    output_dir: Path = typer.Option(..., help="Root folder to write OCR outputs (e.g., ocr_pages/fr)"),
    vllm_url: str = typer.Option("http://localhost:8000/v1", help="vLLM OpenAI-compatible base URL (ends with /v1)"),
    model: str = typer.Option("deepseek-ai/DeepSeek-OCR-2", help="Model name as exposed by vLLM"),
    dpi: int = typer.Option(300, help="Render DPI for OCR pages"),
    workers: int = typer.Option(2, help="Number of parallel PDF workers"),
    force: bool = typer.Option(False, help="Reprocess even if output exists"),
):
    """
    Walk input_dir recursively, OCR each PDF, and write per-page JSONL in output_dir preserving tree structure.
    """
    input_dir = input_dir.resolve()
    output_dir = output_dir.resolve()

    rprint(f"[bold]Input:[/bold]  {input_dir}")
    rprint(f"[bold]Output:[/bold] {output_dir}")
    rprint(f"[bold]vLLM:[/bold]   {vllm_url}")
    rprint(f"[bold]Model:[/bold]  {model}")
    rprint(f"[bold]DPI:[/bold]    {dpi}")
    rprint(f"[bold]Workers:[/bold] {workers}")

    run_ocr_over_tree(
        input_root=input_dir,
        output_root=output_dir,
        vllm_url=vllm_url,
        model=model,
        dpi=dpi,
        workers=workers,
        force=force,
    )