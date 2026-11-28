# Lens Multimodal Image Search
## Multi-Query Retrieval Benchmark

Generated: 2026-11-29T02:07:37+05:30

### Evaluation overview
- Evaluation log records inspected: 11
- Invalid or incomplete records skipped: 0

---

## Benchmark: jinaai/jina-clip-v2

- **Corpus ID:** `3f38513180f4804835ebbca558d531f16d8714b389242c40ac2e7301fc31d9ca`
- **Cutoff:** 5
- **Unique queries evaluated:** 7

### Aggregate retrieval metrics

| Metric | Result |
|---|---:|
| Mean Precision@5 | 0.2571 |
| Mean Recall@5 | 0.4190 |
| mAP@5 | 0.3095 |

### Query latency

| Metric | Latency |
|---|---:|
| Mean | 3198.85 ms |
| Median | 3120.30 ms |

### Per-query results

| Query | Relevant | Hits | Precision | Recall | AP | Latency |
|---|---:|---:|---:|---:|---:|---:|
| National parks poster | 2 | 1 | 0.200 | 0.500 | 0.500 | 3832.02 ms |
| A historical map | 2 | 2 | 0.400 | 1.000 | 0.583 | 3028.34 ms |
| A black and white portrait photograph of a person | 6 | 2 | 0.400 | 0.333 | 0.233 | 3191.24 ms |
| Historical buildings and architectural structures | 1 | 0 | 0.000 | 0.000 | 0.000 | 3138.55 ms |
| A group of people sitting together around a table | 2 | 1 | 0.200 | 0.500 | 0.250 | 3031.30 ms |
| An aerial photograph of a landscape or city viewed from above | 3 | 0 | 0.000 | 0.000 | 0.000 | 3050.17 ms |
| A photograph of a man | 5 | 3 | 0.600 | 0.600 | 0.600 | 3120.30 ms |

---

## Benchmark: jinaai/jina-clip-v2

- **Corpus ID:** `77a6b9d5b77b399ad3f234d3e82b4c07e17b8608498f35e75c93d9c9d1572b46`
- **Cutoff:** 5
- **Unique queries evaluated:** 1

### Aggregate retrieval metrics

| Metric | Result |
|---|---:|
| Mean Precision@5 | 0.2000 |
| Mean Recall@5 | 1.0000 |
| mAP@5 | 1.0000 |

### Query latency

| Metric | Latency |
|---|---:|
| Mean | 4230.19 ms |
| Median | 4230.19 ms |

### Per-query results

| Query | Relevant | Hits | Precision | Recall | AP | Latency |
|---|---:|---:|---:|---:|---:|---:|
| A bird sitting on a tree branch | 1 | 1 | 0.200 | 1.000 | 1.000 | 4230.19 ms |

---

## Evaluation methodology

- Only text-to-image semantic evaluations without tag filtering are included.
- The latest valid evaluation is retained for each unique query.
- Precision@K uses K as its denominator.
- Recall@K measures retrieved relevant images against all manually labelled relevant images.
- AP@K uses min(number of relevant images, K) as its denominator.
- mAP@K is the unweighted mean of per-query AP@K.
- Aggregate metrics are macro-averaged across unique queries.

## Limitations

- Relevance labels are manually assigned.
- Results depend on the selected image corpus and evaluation queries.
- A small number of queries is insufficient to establish broad retrieval performance.
- Latency is measured at the application level and may vary with hardware and runtime conditions.
