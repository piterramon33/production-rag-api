"""Command line: ``medrag ingest``, ``ask``, ``docs``, ``serve`` and ``eval``."""

from __future__ import annotations

import argparse
import json
import os
import sys
import textwrap
import urllib.request
from pathlib import Path

from .generation import GenerationError
from .index import DEFAULT_INDEX_PATH, CorpusIndex
from .models import Answer, DocType
from .pipeline import MedicalRAG, build_generator, open_rag


def _load_index(path: Path) -> CorpusIndex:
    if not path.exists():
        sys.exit(f"No index at {path}. Build one first: medrag ingest <folder-of-documents>")
    return CorpusIndex.load(path)


def _cmd_ingest(args: argparse.Namespace) -> None:
    source = Path(args.path)
    if not source.exists():
        sys.exit(f"Not found: {source}")
    index = CorpusIndex.load(args.index) if args.index.exists() and not args.rebuild else CorpusIndex()
    added = index.ingest(source, max_words=args.chunk_words)
    if not added:
        sys.exit(f"No supported documents (.md, .txt, .pdf) found under {source}")
    index.save(args.index)
    for document in added:
        print(f"  + [{document.doc_type.value}] {document.title}")
    print(
        f"Indexed {len(added)} document(s). Index now holds {len(index.documents)} document(s), "
        f"{len(index.chunks)} passages -> {args.index}"
    )


def _print_answer(answer: Answer) -> None:
    width = 96
    print()
    for line in answer.text().splitlines():
        print(textwrap.fill(line, width, subsequent_indent="  ") if line.strip() else "")
    confidence = answer.confidence
    print(f"\nConfidence: {confidence.label.replace('_', ' ').upper()} ({confidence.score:.2f})")
    for name, value in confidence.components.items():
        print(f"  {name:<18} {value:.2f}  (weight {confidence.weights.get(name, 0):.2f})")
    for reason in confidence.rationale:
        print(textwrap.fill(reason, width, initial_indent="  - ", subsequent_indent="    "))
    if answer.citations:
        print("\nSources:")
        for citation in answer.citations:
            details = [citation.doc_type.value.replace("_", " ")]
            details += [str(v) for v in (citation.organization, citation.year) if v]
            if citation.section:
                details.append(f"section: {citation.section}")
            if citation.page:
                details.append(f"p. {citation.page}")
            if citation.synthetic:
                details.append("SYNTHETIC DEMO")
            print(f"  [{citation.number}] {citation.title} ({'; '.join(details)})")
            if citation.url:
                print(f"      {citation.url}")
    elif answer.retrieved:
        print("\nClosest passages (not used as evidence):")
        for item in answer.retrieved[:3]:
            print(f"  - {item.document.title} (question coverage {item.query_coverage:.0%})")
    for warning in answer.warnings:
        print(textwrap.fill(f"Warning: {warning}", width, subsequent_indent="  "))
    print(f"\nGenerator: {answer.generator}")
    print(textwrap.fill(answer.disclaimer, width))


def _cmd_ask(args: argparse.Namespace) -> None:
    if not args.index.exists():
        sys.exit(f"No index at {args.index}. Build one first: medrag ingest <folder-of-documents>")
    try:
        rag = open_rag(args.index, args.generator, top_k=args.top_k)
        answer = rag.ask(
            args.question,
            doc_types=[DocType(t) for t in args.doc_type] if args.doc_type else None,
            min_year=args.min_year,
        )
    except (GenerationError, ValueError, RuntimeError) as exc:
        sys.exit(str(exc))
    if args.json:
        print(answer.model_dump_json(indent=2))
    else:
        _print_answer(answer)


def _cmd_docs(args: argparse.Namespace) -> None:
    index = _load_index(args.index)
    for document in sorted(index.documents.values(), key=lambda d: d.title.lower()):
        flag = " [synthetic demo]" if document.synthetic else ""
        print(f"{document.doc_type.value:<15} {document.year or '----'}  {document.title}{flag}")
    print(f"{len(index.documents)} document(s), {len(index.chunks)} passages")


def _cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    os.environ["MEDRAG_INDEX"] = str(args.index)
    # The app writes its own JSON access log without question text; uvicorn's is redundant.
    uvicorn.run("medrag.api:app", host=args.host, port=args.port, access_log=False)


def _publish_report(url: str, payload: bytes) -> None:
    """POST the report to a running service so its dashboard shows the latest quality."""
    if not url.lower().startswith(("https://", "http://")):
        sys.exit("--publish needs an http(s) URL")
    token = os.environ.get("MEDRAG_ADMIN_TOKEN", "")
    request = urllib.request.Request(
        url.rstrip("/") + "/admin/eval-report", data=payload, method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:  # noqa: S310
            print(f"Published the report to {url} (HTTP {response.status}).")
    except Exception as exc:
        # Publishing is a convenience; the evaluation result itself decides the exit code.
        print(f"Warning: could not publish the report: {type(exc).__name__}: {exc}", file=sys.stderr)


def _cmd_eval(args: argparse.Namespace) -> None:
    from .evaluation import baseline_of, compare_to_baseline, load_cases, run_eval, to_markdown

    try:
        cases = load_cases(args.cases)
        if args.corpus:
            index = CorpusIndex()
            if not index.ingest(Path(args.corpus)):
                sys.exit(f"No supported documents found under {args.corpus}")
        else:
            index = _load_index(args.index)
        rag = MedicalRAG(index, build_generator(args.generator))
        report = run_eval(rag, cases)
    except (GenerationError, ValueError, OSError) as exc:
        sys.exit(str(exc))

    if args.baseline and args.baseline.exists() and not args.update_baseline:
        compare_to_baseline(report, json.loads(args.baseline.read_text(encoding="utf-8")), args.max_drop)

    print(f"Evaluation: {report.passed}/{report.cases} cases passed ({report.pass_rate:.0%}), "
          f"generator {report.generator}")
    for name, value in report.metrics.items():
        if value is not None:
            print(f"  {name:<22} " + (f"{value:.1f} ms" if name.endswith("_ms") else f"{value:.0%}"))
    for result in report.results:
        if not result.passed:
            print(f"  FAIL {result.id}: {'; '.join(result.failures)}")

    payload = report.model_dump_json(indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
        print(f"Report -> {args.output}")
    summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_file:
        with open(summary_file, "a", encoding="utf-8") as handle:
            handle.write(to_markdown(report))
    if args.update_baseline:
        if not args.baseline:
            sys.exit("--update-baseline needs --baseline <file>")
        args.baseline.parent.mkdir(parents=True, exist_ok=True)
        args.baseline.write_text(json.dumps(baseline_of(report), indent=2) + "\n", encoding="utf-8")
        print(f"Baseline -> {args.baseline}")
    if args.publish:
        _publish_report(args.publish, payload.encode("utf-8"))

    problems = list(report.regressions)
    if report.pass_rate < args.min_pass_rate:
        problems.append(f"pass rate {report.pass_rate:.0%} is below the required {args.min_pass_rate:.0%}")
    if problems:
        sys.exit("Evaluation failed: " + "; ".join(problems))


def main(argv: list[str] | None = None) -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        prog="medrag",
        description="Evidence-based answers from clinical guidelines, research papers and "
        "treatment protocols, with citations and confidence scoring.",
    )
    parser.add_argument(
        "--index", type=Path, default=DEFAULT_INDEX_PATH, help="index file (default: %(default)s)"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    ingest = commands.add_parser("ingest", help="index a file or folder of documents")
    ingest.add_argument("path")
    ingest.add_argument("--rebuild", action="store_true", help="discard the existing index first")
    ingest.add_argument("--chunk-words", type=int, default=160, help="target passage size in words")
    ingest.set_defaults(run=_cmd_ingest)

    ask = commands.add_parser("ask", help="ask a clinical question")
    ask.add_argument("question")
    ask.add_argument("--top-k", type=int, default=6, help="passages to retrieve")
    ask.add_argument("--doc-type", action="append", choices=[t.value for t in DocType])
    ask.add_argument("--min-year", type=int, help="ignore sources older than this year")
    ask.add_argument("--generator", choices=["auto", "claude", "extractive"])
    ask.add_argument("--json", action="store_true", help="print the full response as JSON")
    ask.set_defaults(run=_cmd_ask)

    docs = commands.add_parser("docs", help="list indexed documents")
    docs.set_defaults(run=_cmd_docs)

    serve = commands.add_parser("serve", help="run the HTTP API, web UI and dashboard")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(run=_cmd_serve)

    evaluate = commands.add_parser("eval", help="run the evaluation set and gate on the result")
    evaluate.add_argument("--cases", type=Path, default=Path("evals/eval_set.jsonl"))
    evaluate.add_argument("--corpus", help="build a fresh index from this folder (hermetic runs)")
    evaluate.add_argument("--generator", choices=["auto", "claude", "extractive"], default="extractive",
                          help="extractive (default) is deterministic and free: right for CI")
    evaluate.add_argument("--min-pass-rate", type=float, default=0.0, help="fail below this (0-1)")
    evaluate.add_argument("--baseline", type=Path, help="fail if results regress against this file")
    evaluate.add_argument("--max-drop", type=float, default=0.0,
                          help="pass-rate drop against the baseline that is still tolerated")
    evaluate.add_argument("--update-baseline", action="store_true",
                          help="write this run as the new baseline instead of comparing")
    evaluate.add_argument("--output", type=Path, default=Path("eval_report.json"))
    evaluate.add_argument("--publish", metavar="URL",
                          help="POST the report to a running service (uses MEDRAG_ADMIN_TOKEN)")
    evaluate.set_defaults(run=_cmd_eval)

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
