# Lens — Multimodal Image Search Engine

**An AI-powered multimodal image retrieval system using Jina CLIP v2, Qdrant, FastAPI, and Streamlit.**

Lens is an end-to-end image retrieval application that enables users to search image collections through natural language descriptions, visual references, or a combination of both. It combines vision-language embeddings with vector similarity search to retrieve semantically and visually relevant images.

The system is designed around modular backend services, persistent vector storage, metadata-aware retrieval, and measurable retrieval performance.

---

## 1. Project Overview

Traditional image retrieval systems often depend on filenames, manually assigned labels, or exact keyword matching. These approaches struggle when users describe visual content differently from how images are labelled.

Lens addresses this limitation through multimodal representation learning.

It uses **Jina CLIP v2** to map images and text into a shared embedding space, allowing semantic comparisons between different modalities.

### Supported Retrieval Modes

| Retrieval mode | Description |
|---|---|
| Text-to-Image | Retrieve images using natural language queries |
| Image-to-Image | Retrieve visually similar images using a reference image |
| Image + Text | Combine visual and textual representations for contextual retrieval |

---

## 2. System Architecture

```mermaid
flowchart TD
    A[User Interface - Streamlit] --> B[FastAPI Backend]

    B --> C{Retrieval Mode}

    C --> D[Text Encoder]
    C --> E[Image Encoder]
    C --> F[Multimodal Fusion]

    D --> G[Jina CLIP v2]
    E --> G
    F --> G

    G --> H[1024-D Embeddings]

    H --> I[Qdrant Vector Database]

    I --> J[Cosine Similarity Search]
    J --> K[Metadata Filtering]
    K --> L[Ranked Image Results]

    L --> A

    M[Image Upload] --> N[Embedding Generation]
    N --> I

    O[Evaluation Module] --> P[Precision@K / Recall@K / AP@K]
    P --> Q[Benchmark Reports]
```

### Architecture Components

- **Frontend:** Streamlit-based interactive application.
- **Backend:** FastAPI REST API for search, upload, image retrieval, and evaluation.
- **Embedding model:** Jina CLIP v2 for joint image-text representation.
- **Vector database:** Qdrant for persistent vector storage and similarity retrieval.
- **Evaluation:** Custom retrieval evaluation pipeline with JSONL logging and benchmark aggregation.

---

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Vision-language model | Jina CLIP v2 |
| Embedding dimension | 1024 |
| Vector database | Qdrant |
| Similarity metric | Cosine similarity |
| Backend framework | FastAPI |
| Frontend framework | Streamlit |
| Image processing | Pillow |
| Numerical computation | NumPy |
| API communication | REST / HTTP |
| Evaluation | Custom Precision@K, Recall@K, AP@K |
| Data persistence | Local Qdrant storage and JSONL |

---

## 4. Core Engineering Implementation

### 4.1 Multimodal Embedding Generation

Integrated Jina CLIP v2 to generate normalized 1024-dimensional representations of images and natural language queries.

The shared embedding space enables cross-modal similarity comparison without requiring separate retrieval models for every search modality.

Implemented:
- Text embedding generation.
- Image embedding generation.
- Normalized vector representations.
- Consistent embedding dimensionality.
- Reusable embedding pipeline.

### 4.2 Image-to-Image Retrieval

Reference images are encoded into the shared embedding space and compared against indexed image vectors.

The retrieval pipeline:
1. Accepts a reference image.
2. Validates and preprocesses the image.
3. Generates its embedding.
4. Queries Qdrant using vector similarity.
5. Returns ranked image matches with similarity scores.

### 4.3 Combined Image and Text Retrieval

Implemented multimodal query fusion by combining normalized image and text embeddings.

The current fusion strategy is:

\[
v_f = \frac{v_i+v_t}{2}
\]

The resulting vector is L2-normalized before retrieval:

\[
v_{\text{query}} =
\frac{v_f}{\|v_f\|_2}
\]

This enables users to provide both a visual reference and additional semantic context.

### 4.4 Vector Database and Retrieval

Qdrant stores image embeddings alongside associated metadata.

Implemented:
- Persistent local vector storage.
- Cosine similarity-based retrieval.
- Ranked nearest-neighbour search.
- Configurable result limits.
- Minimum similarity filtering.
- Manual and AI-generated tag filtering.
- Image metadata retrieval.

### 4.5 Intelligent Image Indexing

Developed an indexing pipeline that processes image collections and generates searchable vector representations.

The indexing workflow includes:
- Image loading and preprocessing.
- Jina CLIP v2 embedding generation.
- Automatic tag suggestion using image-text similarity.
- Metadata storage.
- Persistent vector indexing.
- Preservation of existing manual tags during re-indexing.

The automatic tagging pipeline uses a predefined vocabulary, a similarity threshold of 0.22, and a maximum of three suggested tags.

### 4.6 Image Upload and Indexing

Implemented an upload pipeline through the FastAPI backend.

Uploaded images are:
- Validated for format and size.
- Converted into RGB representations.
- Encoded into 1024-dimensional embeddings.
- Assigned deterministic SHA-256-based filenames.
- Associated with manual and optional AI-generated tags.
- Indexed in the existing Qdrant collection.

---

## 5. Backend API

The application exposes REST endpoints through FastAPI.

| Endpoint | Method | Functionality |
|---|---|---|
| `/health` | GET | Backend and vector database health |
| `/search/text` | POST | Text-to-image retrieval |
| `/search/image` | POST | Image and combined multimodal retrieval |
| `/upload` | POST | Image upload and indexing |
| `/images/{filename}` | GET | Retrieve indexed image files |
| `/evaluation/catalog` | GET | Load evaluation image gallery |
| `/evaluation/run` | POST | Execute retrieval evaluation |

Interactive API documentation is available through FastAPI Swagger UI.

---

## 6. Retrieval Evaluation and Benchmarking

Implemented a custom evaluation framework to measure retrieval effectiveness using manually labelled relevant images.

### Evaluation Metrics

**Precision@K**

Measures the proportion of retrieved images that are relevant.

\[
P@K=\frac{\text{Relevant retrieved images}}{K}
\]

**Recall@K**

Measures the proportion of all labelled relevant images retrieved within the top K results.

\[
R@K=\frac{\text{Relevant retrieved images}}{\text{Total relevant images}}
\]

**Average Precision@K**

Measures the ranking quality of relevant results.

\[
AP@K =
\frac{\sum_{r=1}^{K}P@r\cdot rel(r)}
{\min(R,K)}
\]

where \(rel(r)\) indicates whether the result at rank \(r\) is relevant, and \(R\) is the total number of labelled relevant images.

**Mean Average Precision@K**

\[
mAP@K=\frac{1}{N}\sum_{i=1}^{N}AP_i@K
\]

### Evaluation Infrastructure

- Interactive relevance labelling.
- Per-query retrieval evaluation.
- Precision@5, Recall@5, and AP@5 calculation.
- Search latency measurement.
- Persistent evaluation logging using JSONL.
- Multi-query benchmark aggregation.
- Duplicate-query handling using the latest evaluation record.

Benchmark reports are generated in Markdown and JSON formats.

**Note:** Reported metrics are dependent on the manually labelled evaluation queries and indexed corpus. A larger, diverse evaluation set is required before making general performance claims.

---

## 7. Interactive Application

The Streamlit interface provides four main modules:

1. **Text Search:** Natural language-based image retrieval.
2. **Image / Combined Search:** Visual similarity search and image-text fusion.
3. **Upload Image:** Upload, tag, embed, and index new images.
4. **Evaluate:** Relevance labelling and quantitative retrieval evaluation.

The interface also displays retrieval scores, metadata, search latency, and backend connection status.

---

## 8. Project Structure

```text
lens-multimodal-image-search/
│
├── api.py
├── streamlit_app.py
├── build_index.py
├── benchmark_report.py
│
├── images/
│   └── Indexed image collection
│
├── image_store/
│   └── Persistent Qdrant storage
│
├── evaluations.jsonl
├── benchmark_report.md
├── benchmark_summary.json
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 9. Installation and Execution

### Prerequisites

- Python 3.12 recommended
- Git
- Internet connection for initial model download

### Step 1: Clone the Repository

```bash
git clone https://github.com/jayytisrivastav/lens-multimodal-image-search.git
cd lens-multimodal-image-search
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

**Windows:**

```powershell
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Prepare the Image Index

Place JPG or PNG images inside the `images/` directory.

Run:

```bash
python build_index.py
```

This generates embeddings and populates the persistent Qdrant collection.

Run this only when initially building or intentionally rebuilding the index.

### Step 5: Start the FastAPI Backend

```bash
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

### Step 6: Start the Streamlit Frontend

Open a second terminal:

```bash
streamlit run streamlit_app.py
```

Application:

```text
http://localhost:8501
```

### Step 7: Generate Benchmark Reports

After running evaluations:

```bash
python benchmark_report.py
```

The script generates:

- `benchmark_report.md`
- `benchmark_summary.json`

---

## 10. Engineering Considerations

The implementation incorporates several practical system-level considerations:

- Persistent vector storage to avoid rebuilding embeddings on every application launch.
- Separation of frontend and backend responsibilities.
- REST-based communication between application layers.
- Image upload validation and file-size constraints.
- Deterministic filenames and point identifiers.
- Metadata-aware retrieval.
- Evaluation logging for reproducibility.
- Configurable retrieval parameters.
- CPU-based model inference in the current implementation.

### Current Limitations and Future Improvements

| Area | Potential improvement |
|---|---|
| Retrieval quality | Larger and more diverse labelled evaluation dataset |
| Embedding performance | GPU acceleration and inference optimization |
| Fusion strategy | Learnable or weighted multimodal fusion |
| Tagging | Open-vocabulary classification and improved thresholds |
| Retrieval scale | Larger-scale vector indexing and benchmarking |
| Deployment | Containerization and production deployment |
| Evaluation | Recall@K curves, nDCG@K and broader benchmark datasets |

---

## 11. Project Outcomes

The implementation demonstrates an end-to-end multimodal retrieval workflow involving:

- Vision-language embedding generation.
- Semantic and visual similarity retrieval.
- Multimodal query fusion.
- Persistent vector database integration.
- REST API development.
- Interactive application development.
- Metadata-aware indexing and filtering.
- Quantitative retrieval evaluation.
- Benchmark generation and performance analysis.

The system has been migrated to a FastAPI + Streamlit architecture and validated with a 102-image local collection during development.

---

## 12. Resume Alignment

**Lens — Multimodal Image Search Engine**

- Engineered a multimodal image retrieval system using Jina CLIP v2, generating normalized 1024-dimensional vision-language embeddings for text-to-image, image-to-image, and combined image-text search.
- Integrated Qdrant vector storage with cosine similarity retrieval, metadata filtering, persistent indexing, and automated tag generation.
- Developed modular FastAPI REST services and an interactive Streamlit interface for semantic retrieval, image uploads, and multimodal query processing.
- Implemented a quantitative evaluation pipeline using Precision@K, Recall@K, AP@K, mAP@K, and query latency, with persistent JSONL logging and automated benchmark reporting.

---

**Built as an applied AI engineering project focused on multimodal representation learning, vector search, retrieval evaluation, and deployable intelligent systems.**