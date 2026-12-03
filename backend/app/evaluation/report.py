from datetime import datetime, timezone


def render_markdown(runs: list[dict], dataset_info: str) -> str:
    cols = ["hit@5", "recall@5", "precision@5", "mrr"]
    lines = [
        "# Retrieval Evaluation Report", "",
        f"_Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')} by `python -m app.evaluation.cli`._", "",
        f"**Dataset:** {dataset_info}", "",
        "| Config | Hit@5 | Recall@5 | Precision@5 | MRR | p50 ms | p95 ms | Reject acc. | False reject |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in runs:
        m = r["metrics"]
        lines.append(f"| {r['name']} | " + " | ".join(f"{m[c]:.3f}" for c in cols)
                     + f" | {m['latency_p50_ms']} | {m['latency_p95_ms']} | {m['rejection_accuracy']:.2f} | {m['false_rejection_rate']:.2f} |")
    base = next((r for r in runs if r["name"] == "baseline"), None)
    if base:
        lines += ["", "## Change vs baseline", ""]
        for r in runs:
            if r is base:
                continue
            d = {c: r["metrics"][c] - base["metrics"][c] for c in cols}
            lines.append(f"- **{r['name']}**: " + ", ".join(f"{c} {v:+.3f}" for c, v in d.items()))
    lines += ["", "## Configs", ""]
    for r in runs:
        lines.append(f"- `{r['name']}`: `{r['config']}`")
    lines += ["", "> Interpretation: write your analysis here after inspecting per-question failures "
              "(`GET /eval/runs/{id}` returns them). Report non-improvements honestly."]
    return "\n".join(lines) + "\n"
