from __future__ import annotations

"""
CLI for offline textbook indexing, batch page/book compilation, server startup,
and thesis ablation / TCO evaluation.
"""

import argparse
import json
import sys

import uvicorn

from backend.catalog import TextbookCatalog
from backend.pipeline.batch_runner import run_compile_all
from backend.pipeline.compiler import compile_static_pdf_page
from backend.pipeline.normalizer import SpeakerVoiceRouter
from eval.ablation import run_synthetic_ablation_suite
from eval.metrics import compute_tco_comparison


def parse_page_spec(spec: str, max_page: int) -> list[int]:
    pages: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            s, e = part.split("-", 1)
            lo = max(1, int(s))
            hi = min(max_page, int(e))
            pages.update(range(lo, hi + 1))
        else:
            p = int(part)
            if 1 <= p <= max_page:
                pages.add(p)
    return sorted(pages)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="englishi", description="英语教材智能点读系统 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("index", help="Scan TEXTBOOK_ROOT and index all PDFs into SQLite")

    p_compile = sub.add_parser("compile", help="Offline pre-compile textbook pages to static Audio Sprites")
    p_compile.add_argument("--book", required=True, help="Book ID or title keyword")
    p_compile.add_argument("--pages", required=True, help="Page range e.g. '10-12' or '6,10,14'")
    p_compile.add_argument("--force", action="store_true", help="Recompile even if cached")

    p_all = sub.add_parser("compile-all", help="Parallel resumable pre-compilation for all textbooks")
    p_all.add_argument("--workers", type=int, default=10, help="Worker process count (default: 10)")
    p_all.add_argument("--ort-threads", type=int, default=2, help="ORT intra-op threads per worker (default: 2)")
    p_all.add_argument("--stage", default=None, help="Optional stage filter e.g. 小学英语 / 初中英语 / 高中英语")
    p_all.add_argument("--book-ids", default=None, help="Optional comma-separated list of book_ids to compile")
    p_all.add_argument("--limit-books", type=int, default=None, help="Limit number of books for benchmarking")
    p_all.add_argument("--cuda", action="store_true", help="Enable CUDAExecutionProvider on NVIDIA GPU")
    p_all.add_argument("--cuda-mem-mb", type=int, default=1536, help="Per-worker GPU VRAM cap in MB")
    p_all.add_argument("--force", action="store_true", help="Recompile already-compiled pages")

    p_serve = sub.add_parser("serve", help="Run FastAPI point-and-read server")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)

    p_eval = sub.add_parser("eval", help="Run 5-level ablation study & TCO benchmark")
    p_eval.add_argument("--json", action="store_true", dest="as_json")

    args = parser.parse_args(argv)
    catalog = TextbookCatalog()

    if args.cmd == "index":
        books = catalog.reindex()
        print(f"Indexed {len(books)} textbooks:")
        by_stage: dict[str, int] = {}
        for b in books:
            by_stage[b.stage] = by_stage.get(b.stage, 0) + 1
        for st, cnt in sorted(by_stage.items()):
            print(f"  - {st}: {cnt} books")
        return 0

    if args.cmd == "compile":
        found = catalog.find_book_by_query(args.book)
        if not found:
            print(f"Book not found matching: {args.book}", file=sys.stderr)
            return 1
        summary, pdf_path = found
        pages = parse_page_spec(args.pages, summary.page_count)
        print(f"Compiling [{summary.book_id}] {summary.title} ({len(pages)} pages: {pages})")
        router = SpeakerVoiceRouter()
        for pnum in pages:
            manifest = compile_static_pdf_page(
                pdf_path,
                summary.book_id,
                pnum,
                force=args.force,
                voice_router=router,
            )
            catalog.mark_page_compiled(summary.book_id, pnum, len(manifest.utterances))
            st = manifest.pipeline_stats
            print(
                f"  Page {pnum:03d}: {len(manifest.utterances)} utterances, "
                f"{len(manifest.filtered_noise)} noise filtered, "
                f"webp={st.get('webp_kb')}KB, opus={st.get('opus_kb')}, "
                f"total={st.get('compile_total_ms')}ms"
            )
        return 0

    if args.cmd == "compile-all":
        book_ids = [s.strip() for s in args.book_ids.split(",") if s.strip()] if args.book_ids else None
        run_compile_all(
            workers=args.workers,
            ort_threads=args.ort_threads,
            stage=args.stage,
            book_ids=book_ids,
            limit_books=args.limit_books,
            force=args.force,
            use_cuda=args.cuda,
            cuda_mem_limit_mb=args.cuda_mem_mb,
        )
        return 0

    if args.cmd == "serve":
        uvicorn.run("backend.app:app", host=args.host, port=args.port, reload=False)
        return 0

    if args.cmd == "eval":
        ablation = run_synthetic_ablation_suite()
        tco = compute_tco_comparison()
        if args.as_json:
            print(json.dumps({"ablation": ablation, "tco": tco}, ensure_ascii=False, indent=2))
        else:
            print("=== Five-Level Ablation Study (Section 3.3) ===")
            for row in ablation:
                print(
                    f"  {row['stage']:34s} | NLR={row['nlr']:.3f} | TRR={row['trr']:.3f} | "
                    f"CER={row['cer']:.4f} | WER={row['wer']:.4f} | "
                    f"tau={row['kendall_tau']:.3f} | ARD={row['ard']:.4f} | "
                    f"gF1@0.7={row['gf1_07']:.3f}"
                )
            print("\n=== TCO Benchmark (Section 2.5, RMB) ===")
            for row in tco:
                print(
                    f"  {row['plan']:36s} | 1-book={row['single_book_rmb']:7.2f} | "
                    f"12-books={row['twelve_books_rmb']:8.2f} | "
                    f"semester_100stu={row['semester_total_rmb']:8.2f} | latency={row['click_latency']}"
                )
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
