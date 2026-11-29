from __future__ import annotations

"""
Resumable Multi-Process Batch Compiler for All 55+ Textbooks.

Architecture optimized for Apple Silicon multi-core CPUs:
- Spawns N isolated worker processes (`spawn` start method — safe for macOS ObjC/ORT/espeak-ng)
- Pins ONNXRuntime intra-op threads per worker (`ORT_THREADS`) to saturate all cores without thrashing
- Uses Graham's LPT scheduling (largest books first) with local-cached books before cloud-only books
- Pre-warms cloud-only Google Drive PDFs in a background thread so FileProvider downloads overlap compute
- Single coordinator writes SQLite `compiled_pages` (WAL mode) and atomic `data/compile_progress.json`
- Automatically skips already-compiled `pNNN.json` pages for 100% crash-safe resumability
"""

from concurrent.futures import ThreadPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import threading
import time
from typing import Any, Optional

import pymupdf

from backend.catalog import TextbookCatalog
from backend.config import BOOKS_DATA_DIR, DATA_DIR, RENDER_DPI, ensure_dirs
from backend.pipeline.compiler import compile_static_pdf_page
from backend.pipeline.normalizer import SpeakerVoiceRouter

PROGRESS_PATH = Path(os.getenv("COMPILE_PROGRESS_FILE", str(DATA_DIR / "compile_progress.json")))
ERROR_LOG_PATH = Path(os.getenv("COMPILE_ERROR_LOG", str(DATA_DIR / "compile_all_errors.log")))
RUN_LOG_PATH = Path(os.getenv("COMPILE_RUN_LOG", str(DATA_DIR / "compile_all.log")))


def _safe_log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    try:
        with open(RUN_LOG_PATH, "a", encoding="utf-8") as lf:
            lf.write(line + "\n")
    except Exception:
        pass
    try:
        print(line, flush=True)
    except BrokenPipeError:
        pass


def _is_locally_cached(pdf_path: Path) -> bool:
    try:
        return os.stat(pdf_path).st_blocks > 0
    except OSError:
        return False


def _prefetch_cloud_pdf(pdf_path_str: str) -> tuple[str, int, Optional[str]]:
    """Read a cloud-only Google Drive PDF sequentially so macOS FileProvider caches it locally."""
    p = Path(pdf_path_str)
    try:
        with open(p, "rb") as f:
            while f.read(4 * 1024 * 1024):
                pass
        with pymupdf.open(str(p)) as doc:
            return pdf_path_str, len(doc), None
    except Exception as exc:
        return pdf_path_str, 0, str(exc)


def _worker_init(ort_threads: int, use_cuda: bool, cuda_mem_limit_mb: int) -> None:
    os.environ["ORT_THREADS"] = str(ort_threads)
    os.environ["USE_CUDA"] = "1" if use_cuda else "0"
    os.environ["CUDA_MEM_LIMIT_MB"] = str(cuda_mem_limit_mb)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    try:
        import cv2

        cv2.setNumThreads(1)
    except Exception:
        pass


def _compile_book_worker(args: tuple[str, str, str, bool, int, Any]) -> dict:
    """Worker entrypoint: compile every uncompiled page of one textbook sequentially for voice consistency."""
    book_id, title, pdf_path_str, force, dpi, progress_q = args
    pdf_path = Path(pdf_path_str)
    book_dir = BOOKS_DATA_DIR / book_id
    book_dir.mkdir(parents=True, exist_ok=True)

    t_book = time.perf_counter()
    compiled = 0
    skipped = 0
    failed = 0
    page_count = 0

    try:
        doc = pymupdf.open(str(pdf_path))
        page_count = len(doc)
    except Exception as exc:
        progress_q.put(
            {
                "type": "book_error",
                "book_id": book_id,
                "title": title,
                "error": f"open_pdf_failed: {exc}",
            }
        )
        return {
            "book_id": book_id,
            "title": title,
            "page_count": 0,
            "compiled": 0,
            "skipped": 0,
            "failed": 1,
            "elapsed_s": round(time.perf_counter() - t_book, 1),
        }

    progress_q.put(
        {
            "type": "book_start",
            "book_id": book_id,
            "title": title,
            "page_count": page_count,
        }
    )

    router = SpeakerVoiceRouter()
    try:
        for pnum in range(1, page_count + 1):
            manifest_path = book_dir / f"p{pnum:03d}.json"
            if manifest_path.exists() and not force:
                skipped += 1
                progress_q.put(
                    {
                        "type": "page_done",
                        "book_id": book_id,
                        "page_num": pnum,
                        "page_count": page_count,
                        "skipped": True,
                        "utterances": -1,
                        "elapsed_ms": 0.0,
                        "error": None,
                    }
                )
                continue

            t_p = time.perf_counter()
            try:
                manifest = compile_static_pdf_page(
                    pdf_path,
                    book_id,
                    pnum,
                    dpi=dpi,
                    force=force,
                    voice_router=router,
                    pdf_doc=doc,
                )
                compiled += 1
                progress_q.put(
                    {
                        "type": "page_done",
                        "book_id": book_id,
                        "page_num": pnum,
                        "page_count": page_count,
                        "skipped": False,
                        "utterances": len(manifest.utterances),
                        "elapsed_ms": round((time.perf_counter() - t_p) * 1000, 1),
                        "error": None,
                    }
                )
            except Exception as exc:
                failed += 1
                progress_q.put(
                    {
                        "type": "page_done",
                        "book_id": book_id,
                        "page_num": pnum,
                        "page_count": page_count,
                        "skipped": False,
                        "utterances": 0,
                        "elapsed_ms": round((time.perf_counter() - t_p) * 1000, 1),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
    finally:
        doc.close()

    elapsed = round(time.perf_counter() - t_book, 1)
    progress_q.put(
        {
            "type": "book_done",
            "book_id": book_id,
            "title": title,
            "page_count": page_count,
            "compiled": compiled,
            "skipped": skipped,
            "failed": failed,
            "elapsed_s": elapsed,
        }
    )
    return {
        "book_id": book_id,
        "title": title,
        "page_count": page_count,
        "compiled": compiled,
        "skipped": skipped,
        "failed": failed,
        "elapsed_s": elapsed,
    }


def _write_progress_atomic(payload: dict) -> None:
    tmp = PROGRESS_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(PROGRESS_PATH)


def read_compile_progress() -> dict:
    if not PROGRESS_PATH.exists():
        return {"running": False, "status": "idle"}
    try:
        return json.loads(PROGRESS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {"running": False, "status": "unknown"}


def run_compile_all(
    workers: int = 10,
    ort_threads: int = 2,
    stage: Optional[str] = None,
    book_ids: Optional[list[str]] = None,
    limit_books: Optional[int] = None,
    force: bool = False,
    dpi: int = RENDER_DPI,
    use_cuda: bool = False,
    cuda_mem_limit_mb: int = 1536,
) -> dict:
    """Compile all indexed textbooks concurrently with crash-safe resumability."""
    ensure_dirs()
    catalog = TextbookCatalog()
    catalog.reindex()

    books = catalog.list_books(stage=stage)
    if book_ids:
        wanted = set(book_ids)
        books = [b for b in books if b.book_id in wanted]
    # Build task list with pdf_path from SQLite without eagerly opening cloud-only PDFs
    with catalog._connect() as conn:
        path_map = {
            r["book_id"]: Path(r["pdf_path"])
            for r in conn.execute("SELECT book_id, pdf_path FROM books").fetchall()
        }

    # Partition local vs cloud-only; LPT order (largest books first) minimizes straggler tail
    local_books = []
    cloud_books = []
    for b in books:
        p = path_map.get(b.book_id)
        if not p or not p.exists():
            continue
        if _is_locally_cached(p):
            local_books.append((b, p))
        else:
            cloud_books.append((b, p))

    local_books.sort(key=lambda x: x[0].file_size_mb, reverse=True)
    cloud_books.sort(key=lambda x: x[0].file_size_mb, reverse=True)
    ordered = [*local_books, *cloud_books]
    if limit_books:
        ordered = ordered[:limit_books]

    total_books = len(ordered)
    if total_books == 0:
        return {"running": False, "status": "empty", "books_total": 0}

    # Pre-warm cloud-only PDFs concurrently in a background thread while local books compile
    prefetch_pool: Optional[ThreadPoolExecutor] = None
    cloud_targets = [str(p) for _, p in ordered if not _is_locally_cached(p)]
    if cloud_targets:
        prefetch_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="gdrive-prefetch")
        for cp in cloud_targets:
            prefetch_pool.submit(_prefetch_cloud_pdf, cp)

    started_at = time.time()
    state: dict[str, Any] = {
        "running": True,
        "status": "running",
        "started_at": started_at,
        "elapsed_s": 0.0,
        "workers": workers,
        "ort_threads": ort_threads,
        "books_total": total_books,
        "books_done": 0,
        "pages_compiled": 0,
        "pages_skipped": 0,
        "pages_failed": 0,
        "pages_total_known": sum(b.page_count for b, _ in ordered if b.page_count > 0),
        "pages_estimated_total": sum(
            b.page_count if b.page_count > 0 else 120 for b, _ in ordered
        ),
        "pages_per_min": 0.0,
        "eta_min": None,
        "active_books": [],
        "recent_errors": [],
    }
    book_pages_known: dict[str, int] = {b.book_id: b.page_count for b, _ in ordered}
    active_book_titles: dict[str, str] = {}
    _write_progress_atomic(state)

    ctx = mp.get_context("spawn")
    manager = ctx.Manager()
    progress_q = manager.Queue()
    stop_listener = threading.Event()
    last_flush = [0.0]

    def _update_rates() -> None:
        elapsed = max(0.1, time.time() - started_at)
        state["elapsed_s"] = round(elapsed, 1)
        compiled_now = state["pages_compiled"]
        rate = compiled_now / (elapsed / 60.0)
        state["pages_per_min"] = round(rate, 2)
        est_total = sum(v if v > 0 else 120 for v in book_pages_known.values())
        state["pages_total_known"] = sum(v for v in book_pages_known.values() if v > 0)
        state["pages_estimated_total"] = est_total
        remaining = max(0, est_total - (state["pages_compiled"] + state["pages_skipped"] + state["pages_failed"]))
        state["eta_min"] = round(remaining / rate, 1) if rate > 0.1 else None
        state["active_books"] = list(active_book_titles.values())[:workers]

    def _drain_events() -> None:
        while not stop_listener.is_set() or not progress_q.empty():
            try:
                ev = progress_q.get(timeout=0.3)
            except queue.Empty:
                continue

            etype = ev["type"]
            if etype == "book_start":
                bid = ev["book_id"]
                pcount = int(ev["page_count"])
                book_pages_known[bid] = pcount
                active_book_titles[bid] = ev["title"]
                catalog.update_page_count(bid, pcount)
                _update_rates()
                _write_progress_atomic(state)

            elif etype == "page_done":
                bid = ev["book_id"]
                pnum = int(ev["page_num"])
                if ev["error"]:
                    state["pages_failed"] += 1
                    msg = f"{bid} P{pnum:03d}: {ev['error']}"
                    state["recent_errors"] = (state["recent_errors"] + [msg])[-25:]
                    with open(ERROR_LOG_PATH, "a", encoding="utf-8") as ef:
                        ef.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")
                elif ev["skipped"]:
                    state["pages_skipped"] += 1
                    catalog.mark_page_compiled(bid, pnum, 0)
                else:
                    state["pages_compiled"] += 1
                    catalog.mark_page_compiled(bid, pnum, int(ev["utterances"]))

                now = time.time()
                done_total = state["pages_compiled"] + state["pages_skipped"] + state["pages_failed"]
                if now - last_flush[0] >= 2.0:
                    _update_rates()
                    _write_progress_atomic(state)
                    last_flush[0] = now
                if state["pages_compiled"] > 0 and state["pages_compiled"] % 25 == 0 and not ev["skipped"]:
                    _update_rates()
                    _safe_log(
                        f"[PROGRESS] books={state['books_done']}/{total_books} "
                        f"pages={done_total}/{state['pages_estimated_total']} "
                        f"(new={state['pages_compiled']}, skip={state['pages_skipped']}, err={state['pages_failed']}) "
                        f"rate={state['pages_per_min']:.1f} p/min ETA={state['eta_min']} min"
                    )

            elif etype == "book_done":
                bid = ev["book_id"]
                active_book_titles.pop(bid, None)
                state["books_done"] += 1
                _update_rates()
                _write_progress_atomic(state)
                _safe_log(
                    f"[BOOK {state['books_done']:02d}/{total_books:02d}] {ev['title']} "
                    f"({ev['page_count']}p: new={ev['compiled']}, skip={ev['skipped']}, err={ev['failed']}, "
                    f"{ev['elapsed_s']}s) | rate={state['pages_per_min']:.1f} p/min ETA={state['eta_min']} min"
                )

            elif etype == "book_error":
                bid = ev["book_id"]
                active_book_titles.pop(bid, None)
                state["books_done"] += 1
                state["pages_failed"] += 1
                msg = f"{bid} ({ev['title']}): {ev['error']}"
                state["recent_errors"] = (state["recent_errors"] + [msg])[-25:]
                with open(ERROR_LOG_PATH, "a", encoding="utf-8") as ef:
                    ef.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")
                _update_rates()
                _write_progress_atomic(state)
                _safe_log(f"[BOOK ERROR] {msg}")

    listener = threading.Thread(target=_drain_events, daemon=True)
    listener.start()

    _safe_log(
        f"Starting compile-all: {total_books} books "
        f"(local={len(local_books)}, cloud_prefetch={len(cloud_targets)}), "
        f"workers={workers}, ort_threads={ort_threads}"
    )

    task_args = [
        (b.book_id, b.title, str(p), force, dpi, progress_q)
        for b, p in ordered
    ]

    try:
        with ctx.Pool(
            processes=workers,
            initializer=_worker_init,
            initargs=(ort_threads, use_cuda, cuda_mem_limit_mb),
            maxtasksperchild=2 if not use_cuda else 4,
        ) as pool:
            for _ in pool.imap_unordered(_compile_book_worker, task_args):
                pass
    finally:
        stop_listener.set()
        listener.join(timeout=15)
        if prefetch_pool is not None:
            prefetch_pool.shutdown(wait=False, cancel_futures=True)
        manager.shutdown()

    _update_rates()
    state["running"] = False
    state["status"] = "completed"
    state["finished_at"] = time.time()
    state["eta_min"] = 0.0
    _write_progress_atomic(state)
    _safe_log(
        f"[DONE] Compiled {state['books_done']}/{total_books} books, "
        f"new={state['pages_compiled']}, skipped={state['pages_skipped']}, "
        f"failed={state['pages_failed']} in {state['elapsed_s']}s "
        f"({state['pages_per_min']:.1f} pages/min)."
    )
    return state
