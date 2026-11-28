
import json
from collections import defaultdict
from datetime import datetime
from math import isfinite
from pathlib import Path
from statistics import mean, median


ROOT = Path(__file__).resolve().parent

LOG_FILE = ROOT / "evaluations.jsonl"
MARKDOWN_REPORT = ROOT / "benchmark_report.md"
JSON_REPORT = ROOT / "benchmark_summary.json"

EVALUATION_MODE = "text_to_image_semantic_no_tags"


def clean_names(values):
    """Extract valid, unique image names while preserving ranking order."""
    if not isinstance(values, (list, tuple)):
        return []

    names = []
    seen = set()

    for item in values:
        if isinstance(item, dict):
            name = item.get("name")
        else:
            name = item

        if not isinstance(name, str):
            continue

        name = name.strip()

        if name and name not in seen:
            seen.add(name)
            names.append(name)

    return names


def average_precision_at_k(returned, relevant, k):
    """Calculate AP@K using the standard truncated relevance denominator."""
    relevant = set(relevant)
    hits = 0
    precision_sum = 0.0

    for rank, name in enumerate(returned[:k], start=1):
        if name in relevant:
            hits += 1
            precision_sum += hits / rank

    denominator = min(len(relevant), k)

    return precision_sum / denominator if denominator else 0.0


def calculate_metrics(record):
    """Calculate retrieval metrics for one evaluation record."""
    try:
        k = int(record.get("k", 5))

        relevant = clean_names(record.get("relevant", []))
        returned = clean_names(record.get("returned", []))

        latency = float(record["search_seconds"])

        if k < 1 or not relevant:
            return None

        if not isfinite(latency) or latency < 0:
            return None

        top_k = returned[:k]
        relevant_set = set(relevant)

        hits = sum(name in relevant_set for name in top_k)

        return {
            "k": k,
            "relevant_count": len(relevant),
            "returned_count": len(top_k),
            "hits": hits,
            "precision": hits / k,
            "recall": hits / len(relevant),
            "ap": average_precision_at_k(
                top_k, relevant_set, k
            ),
            "latency_seconds": latency,
            "latency_ms": latency * 1000,
        }

    except (KeyError, TypeError, ValueError):
        return None


def timestamp_key(value):
    """Create a sortable timestamp key."""
    if not value:
        return (0, "")

    value = str(value)

    try:
        parsed = datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )
        return (1, parsed.timestamp())

    except (ValueError, OverflowError):
        return (0, value)


def load_evaluations():
    """Load valid records and retain the latest run per unique query."""
    groups = defaultdict(dict)

    invalid_count = 0
    line_count = 0

    with LOG_FILE.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            line_count += 1

            try:
                record = json.loads(line)

                if not isinstance(record, dict):
                    invalid_count += 1
                    continue

                if record.get("mode") != EVALUATION_MODE:
                    continue

                query = record.get("query", "")

                if not isinstance(query, str) or not query.strip():
                    invalid_count += 1
                    continue

                metrics = calculate_metrics(record)

                if metrics is None:
                    invalid_count += 1
                    continue

                model = record.get("model") or "Unknown"
                corpus_token = record.get("corpus_token") or "Unknown"

                key = (
                    str(corpus_token),
                    str(model),
                    metrics["k"],
                )

                query_key = query.strip().casefold()

                current_timestamp = timestamp_key(
                    record.get("timestamp")
                )

                previous = groups[key].get(query_key)

                # Later records win when timestamps are identical.
                current_order = (current_timestamp, line_number)

                if previous is None or current_order > previous["order"]:
                    groups[key][query_key] = {
                        "order": current_order,
                        "record": record,
                        "metrics": metrics,
                    }

            except (json.JSONDecodeError, TypeError, ValueError):
                invalid_count += 1

    return groups, line_count, invalid_count


def markdown_cell(value):
    """Keep query text safe inside Markdown tables."""
    return str(value).replace("|", "\\|").replace("\n", " ")


def build_reports(groups, line_count, invalid_count):
    """Generate Markdown and JSON benchmark reports."""
    markdown = []
    json_groups = []

    markdown.append("# Lens Multimodal Image Search")
    markdown.append("## Multi-Query Retrieval Benchmark")
    markdown.append("")
    markdown.append(
        f"Generated: {datetime.now().astimezone().isoformat(timespec='seconds')}"
    )
    markdown.append("")
    markdown.append("### Evaluation overview")
    markdown.append(f"- Evaluation log records inspected: {line_count}")
    markdown.append(f"- Invalid or incomplete records skipped: {invalid_count}")
    markdown.append("")

    for (corpus_token, model, k), query_records in groups.items():

        results = list(query_records.values())

        if not results:
            continue

        metrics_list = [item["metrics"] for item in results]

        precisions = [m["precision"] for m in metrics_list]
        recalls = [m["recall"] for m in metrics_list]
        average_precisions = [m["ap"] for m in metrics_list]
        latencies = [m["latency_ms"] for m in metrics_list]

        summary = {
            "model": model,
            "corpus_token": corpus_token,
            "k": k,
            "unique_queries": len(results),
            "mean_precision_at_k": mean(precisions),
            "mean_recall_at_k": mean(recalls),
            "map_at_k": mean(average_precisions),
            "mean_latency_ms": mean(latencies),
            "median_latency_ms": median(latencies),
        }

        json_groups.append({
            **summary,
            "queries": [
                {
                    "query": item["record"].get("query", ""),
                    **item["metrics"],
                }
                for item in results
            ],
        })

        markdown.append("---")
        markdown.append("")
        markdown.append(f"## Benchmark: {model}")
        markdown.append("")
        markdown.append(f"- **Corpus ID:** `{corpus_token}`")
        markdown.append(f"- **Cutoff:** {k}")
        markdown.append(f"- **Unique queries evaluated:** {len(results)}")
        markdown.append("")

        markdown.append("### Aggregate retrieval metrics")
        markdown.append("")
        markdown.append("| Metric | Result |")
        markdown.append("|---|---:|")
        markdown.append(
            f"| Mean Precision@{k} | {summary['mean_precision_at_k']:.4f} |"
        )
        markdown.append(
            f"| Mean Recall@{k} | {summary['mean_recall_at_k']:.4f} |"
        )
        markdown.append(
            f"| mAP@{k} | {summary['map_at_k']:.4f} |"
        )
        markdown.append("")

        markdown.append("### Query latency")
        markdown.append("")
        markdown.append("| Metric | Latency |")
        markdown.append("|---|---:|")
        markdown.append(
            f"| Mean | {summary['mean_latency_ms']:.2f} ms |"
        )
        markdown.append(
            f"| Median | {summary['median_latency_ms']:.2f} ms |"
        )
        markdown.append("")

        markdown.append("### Per-query results")
        markdown.append("")
        markdown.append(
            "| Query | Relevant | Hits | Precision | Recall | AP | Latency |"
        )
        markdown.append(
            "|---|---:|---:|---:|---:|---:|---:|"
        )

        for item in results:
            query = markdown_cell(item["record"].get("query", ""))
            m = item["metrics"]

            markdown.append(
                f"| {query} "
                f"| {m['relevant_count']} "
                f"| {m['hits']} "
                f"| {m['precision']:.3f} "
                f"| {m['recall']:.3f} "
                f"| {m['ap']:.3f} "
                f"| {m['latency_ms']:.2f} ms |"
            )

        markdown.append("")

    markdown.extend([
        "---",
        "",
        "## Evaluation methodology",
        "",
        "- Only text-to-image semantic evaluations without tag filtering are included.",
        "- The latest valid evaluation is retained for each unique query.",
        "- Precision@K uses K as its denominator.",
        "- Recall@K measures retrieved relevant images against all manually labelled relevant images.",
        "- AP@K uses min(number of relevant images, K) as its denominator.",
        "- mAP@K is the unweighted mean of per-query AP@K.",
        "- Aggregate metrics are macro-averaged across unique queries.",
        "",
        "## Limitations",
        "",
        "- Relevance labels are manually assigned.",
        "- Results depend on the selected image corpus and evaluation queries.",
        "- A small number of queries is insufficient to establish broad retrieval performance.",
        "- Latency is measured at the application level and may vary with hardware and runtime conditions.",
        "",
    ])

    json_data = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "source_file": LOG_FILE.name,
        "records_inspected": line_count,
        "invalid_records_skipped": invalid_count,
        "benchmark_groups": json_groups,
    }

    return "\n".join(markdown), json_data


def main():
    if not LOG_FILE.exists():
        print("ERROR: evaluations.jsonl not found.")
        print("Run evaluations through the Streamlit application first.")
        return

    groups, line_count, invalid_count = load_evaluations()

    if not groups:
        print("No valid benchmark records found.")
        return

    markdown, json_data = build_reports(
        groups,
        line_count,
        invalid_count,
    )

    MARKDOWN_REPORT.write_text(markdown, encoding="utf-8")

    JSON_REPORT.write_text(
        json.dumps(json_data, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("LENS MULTIMODAL IMAGE SEARCH - FINAL BENCHMARK")
    print("=" * 60)

    print(f"Records inspected: {line_count}")
    print(f"Invalid records skipped: {invalid_count}")

    for group in json_data["benchmark_groups"]:
        print(f"\nModel: {group['model']}")
        print(f"Unique queries: {group['unique_queries']}")
        print(
            f"Mean Precision@{group['k']}: "
            f"{group['mean_precision_at_k']:.4f}"
        )
        print(
            f"Mean Recall@{group['k']}: "
            f"{group['mean_recall_at_k']:.4f}"
        )
        print(
            f"mAP@{group['k']}: "
            f"{group['map_at_k']:.4f}"
        )
        print(
            f"Mean latency: "
            f"{group['mean_latency_ms']:.2f} ms"
        )
        print(
            f"Median latency: "
            f"{group['median_latency_ms']:.2f} ms"
        )

    print("\n" + "=" * 60)
    print("REPORTS GENERATED SUCCESSFULLY")
    print(f"Markdown: {MARKDOWN_REPORT.name}")
    print(f"JSON:     {JSON_REPORT.name}")
    print("=" * 60)


if __name__ == "__main__":
    main()
