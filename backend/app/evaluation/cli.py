"""Usage: python -m app.evaluation.cli --presets baseline rerank hybrid hybrid_rerank --out ../docs/EVAL_REPORT.md"""
import argparse
from pathlib import Path

from app import db
from app.core.config import get_settings
from app.core.logging import setup_logging
from app.evaluation.dataset import load_dataset
from app.evaluation.presets import PRESETS, preset_config
from app.evaluation.report import render_markdown
from app.evaluation.runner import run_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--presets", nargs="+", default=["baseline", "rerank", "hybrid", "hybrid_rerank"], choices=list(PRESETS))
    ap.add_argument("--out", default="../docs/EVAL_REPORT.md")
    args = ap.parse_args()
    setup_logging(get_settings().log_level)
    db.init_db()
    runs = [run_config(preset_config(p), name=p) for p in args.presets]
    qs = load_dataset(get_settings().eval_dir / "questions.jsonl")
    info = f"{sum(q.answerable for q in qs)} answerable + {sum(not q.answerable for q in qs)} unanswerable questions"
    Path(args.out).write_text(render_markdown(runs, info), encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
