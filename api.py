from contextlib import closing
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter
from typing import Literal
from uuid import NAMESPACE_URL, uuid5

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parent
IMAGES = ROOT / "images"
STORE = ROOT / "image_store"
EVALUATIONS = ROOT / "evaluations.jsonl"

COLLECTION = "images"
MODEL_NAME = "jinaai/jina-clip-v2"
DIMENSIONS = 1024

TAG_THRESHOLD = 0.22
MAX_TAGS = 3
MAX_UPLOAD_BYTES = 16 * 1024 * 1024
MAX_IMAGE_PIXELS = 24_000_000

TAG_LABELS = (
    "car", "truck", "bus", "motorcycle", "bicycle", "airplane", "boat",
    "butterfly", "snake", "bird", "dog", "cat", "horse", "fish",
    "flower", "tree", "forest", "lake", "river", "beach", "mountain",
    "building", "street", "bridge", "food", "fruit", "book", "computer",
    "phone", "chair", "table", "person", "shoe", "bag", "watch",
)


app = FastAPI(
    title="Lens Multimodal Image Search API",
    description=(
        "Jina CLIP v2 semantic image retrieval backed by a local Qdrant "
        "collection."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8501",
        "http://127.0.0.1:8501",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

print(f"Loading {MODEL_NAME} on CPU...")
model = SentenceTransformer(
    MODEL_NAME,
    device="cpu",
    trust_remote_code=True,
    truncate_dim=DIMENSIONS,
)
print("Jina CLIP v2 loaded.")


class TextSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    limit: int = Field(default=5, ge=1, le=20)
    minimum: float = Field(default=-1.0, ge=-1.0, le=1.0)
    tag: str = Field(default="", max_length=80)
    source: Literal["manual", "auto"] = "manual"


class EvaluationRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    relevant: list[str] = Field(min_length=1)
    catalog_token: str = Field(min_length=1)


def get_client() -> QdrantClient:
    """Open the existing local Qdrant database."""
    return QdrantClient(path=str(STORE))


def validate_image_bytes(raw: bytes) -> tuple[Image.Image, str]:
    """Validate an uploaded JPG/PNG and return an EXIF-corrected RGB image."""
    if not raw:
        raise HTTPException(
            status_code=400,
            detail="The uploaded image is empty.",
        )

    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Choose an image smaller than 16 MB.",
        )

    try:
        with Image.open(BytesIO(raw), formats=["PNG", "JPEG"]) as source:
            if source.width * source.height > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    status_code=400,
                    detail="Choose an image under 24 megapixels.",
                )

            image_format = source.format
            image = ImageOps.exif_transpose(source).convert("RGB")

    except HTTPException:
        raise
    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        Image.DecompressionBombError,
    ):
        raise HTTPException(
            status_code=400,
            detail="Choose a readable JPG or PNG image.",
        )

    suffix = ".png" if image_format == "PNG" else ".jpg"
    return image, suffix


def encode_text(query: str) -> np.ndarray:
    """Encode a text query into a normalized 1024-dimensional vector."""
    vector = model.encode(
        query,
        prompt_name="retrieval.query",
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    return np.asarray(vector, dtype=np.float32)


def encode_image(image: Image.Image) -> np.ndarray:
    """Encode an image into a normalized 1024-dimensional vector."""
    vector = model.encode(
        [image],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )[0]
    return np.asarray(vector, dtype=np.float32)


@lru_cache(maxsize=1)
def get_tag_vectors() -> np.ndarray:
    """Encode the fixed tag vocabulary once per API process."""
    vectors = model.encode(
        list(TAG_LABELS),
        prompt_name="retrieval.query",
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)


def suggest_tags(image_vector: np.ndarray) -> list[str]:
    """Return up to three vocabulary tags whose cosine score meets threshold."""
    scores = get_tag_vectors() @ np.asarray(image_vector, dtype=np.float32)
    ranked_indices = np.argsort(scores)[::-1]

    selected = []
    for index in ranked_indices:
        if len(selected) >= MAX_TAGS:
            break

        if float(scores[index]) < TAG_THRESHOLD:
            break

        selected.append(TAG_LABELS[int(index)])

    return selected


def retrieve_photos(
    vector: np.ndarray,
    limit: int = 5,
    minimum: float = -1.0,
    tag: str = "",
    source: Literal["manual", "auto"] = "manual",
) -> list[dict]:
    """Search Qdrant and return image metadata for the Streamlit frontend."""
    conditions = []

    clean_tag = tag.strip().casefold()

    if clean_tag:
        tag_field = "manual_tags" if source == "manual" else "auto_tags"

        conditions.append(
            models.FieldCondition(
                key=tag_field,
                match=models.MatchValue(value=clean_tag),
            )
        )

    query_filter = models.Filter(must=conditions) if conditions else None

    with closing(get_client()) as client:
        if not client.collection_exists(COLLECTION):
            raise HTTPException(
                status_code=503,
                detail=(
                    "The Qdrant image collection is missing. "
                    "Run build_index.py first."
                ),
            )

        response = client.query_points(
            collection_name=COLLECTION,
            query=np.asarray(vector, dtype=np.float32).tolist(),
            query_filter=query_filter,
            score_threshold=None if minimum <= -1.0 else minimum,
            limit=limit,
            with_payload=True,
        )

    photos = []
    seen = set()

    for point in response.points:
        payload = point.payload or {}
        relative_path = payload.get("path", "")

        if not relative_path:
            continue

        name = Path(relative_path).name

        if not name or name in seen:
            continue

        seen.add(name)

        manual_tags = payload.get(
            "manual_tags",
            payload.get("tags", []),
        )
        auto_tags = payload.get("auto_tags", [])

        if isinstance(manual_tags, str):
            manual_tags = [manual_tags]

        if isinstance(auto_tags, str):
            auto_tags = [auto_tags]

        photos.append(
            {
                "name": name,
                "score": float(point.score),
                "manual_tags": manual_tags or [],
                "auto_tags": auto_tags or [],
                "image_url": f"/images/{name}",
            }
        )

    return photos


def make_search_response(
    query: str,
    photos: list[dict],
    seconds: float,
    mode: str,
) -> dict:
    return {
        "query": query,
        "mode": mode,
        "model": MODEL_NAME,
        "dimensions": DIMENSIONS,
        "search_seconds": seconds,
        "count": len(photos),
        "results": photos,
    }


@app.get("/health")
def health():
    try:
        with closing(get_client()) as client:
            exists = client.collection_exists(COLLECTION)

            count = (
                client.count(COLLECTION, exact=True).count
                if exists
                else 0
            )

        return {
            "status": "ok",
            "model": MODEL_NAME,
            "dimensions": DIMENSIONS,
            "collection": COLLECTION,
            "collection_exists": exists,
            "indexed_images": count,
        }

    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Qdrant health check failed: {exc}",
        )


@app.post("/search/text")
def search_text(request: TextSearchRequest):
    started = perf_counter()

    vector = encode_text(request.query.strip())

    photos = retrieve_photos(
        vector=vector,
        limit=request.limit,
        minimum=request.minimum,
        tag=request.tag,
        source=request.source,
    )

    seconds = perf_counter() - started

    return make_search_response(
        request.query,
        photos,
        seconds,
        "text_to_image",
    )


@app.post("/search/image")
def search_image(
    reference: UploadFile = File(...),
    description: str = Form(default=""),
    limit: int = Form(default=5, ge=1, le=20),
    minimum: float = Form(default=-1.0, ge=-1.0, le=1.0),
    tag: str = Form(default=""),
    source: Literal["manual", "auto"] = Form(default="manual"),
):
    if len(description) > 500:
        raise HTTPException(
            status_code=400,
            detail="Keep the description under 500 characters.",
        )

    raw = reference.file.read(MAX_UPLOAD_BYTES + 1)
    image, _ = validate_image_bytes(raw)

    started = perf_counter()
    image_vector = encode_image(image)

    if description.strip():
        text_vector = encode_text(description.strip())

        fused_vector = (image_vector + text_vector) / 2.0
        norm = float(np.linalg.norm(fused_vector))

        if norm < 1e-12:
            raise HTTPException(
                status_code=400,
                detail="Try a different text description.",
            )

        vector = fused_vector / norm
        mode = "image_and_text_to_image"

    else:
        vector = image_vector
        mode = "image_to_image"

    photos = retrieve_photos(
        vector=vector,
        limit=limit,
        minimum=minimum,
        tag=tag,
        source=source,
    )

    seconds = perf_counter() - started

    return make_search_response(
        description.strip(),
        photos,
        seconds,
        mode,
    )


@app.post("/upload")
def upload_image(
    picture: UploadFile = File(...),
    tags: str = Form(default=""),
    auto_tags: bool = Form(default=True),
):
    raw = picture.file.read(MAX_UPLOAD_BYTES + 1)
    image, suffix = validate_image_bytes(raw)

    vector = encode_image(image)

    name = sha256(raw).hexdigest() + suffix
    target = IMAGES / name
    relative_path = f"images/{name}"
    point_id = str(uuid5(NAMESPACE_URL, relative_path))

    manual_tags = sorted(
        {
            item.strip().casefold()
            for item in tags.split(",")
            if item.strip()
        }
    )

    automatic_tags = suggest_tags(vector) if auto_tags else []

    IMAGES.mkdir(parents=True, exist_ok=True)
    created_file = not target.exists()

    with closing(get_client()) as client:
        if not client.collection_exists(COLLECTION):
            raise HTTPException(
                status_code=503,
                detail="Build the image index before uploading.",
            )

        previous = client.retrieve(
            collection_name=COLLECTION,
            ids=[point_id],
            with_payload=True,
        )

        old_payload = (
            previous[0].payload or {}
            if previous
            else {}
        )

        prior_manual = old_payload.get(
            "manual_tags",
            old_payload.get("tags", []),
        )

        if isinstance(prior_manual, str):
            prior_manual = [prior_manual]

        manual_tags = sorted(
            set(manual_tags)
            | {
                str(item).strip().casefold()
                for item in prior_manual
                if str(item).strip()
            }
        )

        payload = dict(old_payload)

        payload.update(
            {
                "path": relative_path,
                "tags": manual_tags,
                "manual_tags": manual_tags,
                "auto_tags": automatic_tags,
            }
        )

        point = models.PointStruct(
            id=point_id,
            vector=vector.tolist(),
            payload=payload,
        )

        try:
            if created_file:
                target.write_bytes(raw)

            client.upsert(
                collection_name=COLLECTION,
                points=[point],
                wait=True,
            )

        except Exception:
            if created_file:
                target.unlink(missing_ok=True)

            raise

    return {
        "message": "Picture indexed.",
        "filename": name,
        "manual_tags": manual_tags,
        "auto_tags": automatic_tags,
        "image_url": f"/images/{name}",
    }


@app.get("/images/{filename}")
def get_image(filename: str):
    # Only allow a plain filename; never accept paths from the request.
    if Path(filename).name != filename or filename in {"", ".", ".."}:
        raise HTTPException(
            status_code=400,
            detail="Invalid image filename.",
        )

    path = IMAGES / filename

    if not path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Image not found.",
        )

    return FileResponse(path)


def evaluation_catalog() -> tuple[list[str], str]:
    """Return indexed image filenames and a token for this corpus version."""
    with closing(get_client()) as client:
        if not client.collection_exists(COLLECTION):
            raise HTTPException(
                status_code=503,
                detail="Build the image index before evaluating.",
            )

        names = set()
        offset = None

        while True:
            points, offset = client.scroll(
                collection_name=COLLECTION,
                limit=100,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )

            for point in points:
                image_path = (point.payload or {}).get("path")

                if image_path:
                    names.add(Path(image_path).name)

            if len(names) > 200:
                raise HTTPException(
                    status_code=400,
                    detail="Evaluation gallery supports up to 200 images.",
                )

            if offset is None:
                break

    catalog = sorted(names)

    if not catalog:
        raise HTTPException(
            status_code=400,
            detail="Upload and index images before evaluating.",
        )

    missing = [
        name for name in catalog
        if not (IMAGES / name).is_file()
    ]

    if missing:
        raise HTTPException(
            status_code=500,
            detail=f"Missing image file(s): {', '.join(missing[:5])}",
        )

    token = sha256(
        json.dumps(catalog).encode("utf-8")
    ).hexdigest()

    return catalog, token


def retrieval_metrics(
    returned_names: list[str],
    relevant_names: list[str],
    k: int = 5,
) -> dict:
    """Calculate Precision@K, Recall@K, and Average Precision@K."""
    if k < 1:
        raise ValueError("k must be positive")

    relevant = set(relevant_names)

    if not relevant:
        raise ValueError("Mark at least one relevant image.")

    returned = list(dict.fromkeys(returned_names))[:k]
    hits = len(set(returned) & relevant)

    precision_at_k = hits / k
    recall_at_k = hits / len(relevant)

    cumulative_hits = 0
    precision_sum = 0.0

    for rank, name in enumerate(returned, start=1):
        if name in relevant:
            cumulative_hits += 1
            precision_sum += cumulative_hits / rank

    denominator = min(len(relevant), k)

    ap_at_k = (
        precision_sum / denominator
        if denominator
        else 0.0
    )

    return {
        "hits": hits,
        "precision_at_5": precision_at_k,
        "recall_at_5": recall_at_k,
        "ap_at_5": ap_at_k,
    }


@app.get("/evaluation/catalog")
def get_evaluation_catalog():
    catalog, token = evaluation_catalog()

    return {
        "catalog": catalog,
        "catalog_token": token,
        "count": len(catalog),
    }


@app.post("/evaluation/run")
def run_evaluation(request: EvaluationRequest):
    catalog, token = evaluation_catalog()
    selected = set(request.relevant)

    if request.catalog_token != token:
        raise HTTPException(
            status_code=409,
            detail="The indexed collection changed. Reload the evaluation gallery.",
        )

    if not selected or not selected.issubset(set(catalog)):
        raise HTTPException(
            status_code=400,
            detail="Select valid relevant images from the gallery.",
        )

    started = perf_counter()

    vector = encode_text(request.query.strip())

    photos = retrieve_photos(
        vector=vector,
        limit=5,
        minimum=-1.0,
    )

    seconds = perf_counter() - started

    metrics = retrieval_metrics(
        [photo["name"] for photo in photos],
        sorted(selected),
        k=5,
    )

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "query": request.query.strip(),
        "mode": "text_to_image_semantic_no_tags",
        "model": MODEL_NAME,
        "dimensions": DIMENSIONS,
        "k": 5,
        "corpus": catalog,
        "corpus_token": token,
        "relevant": sorted(selected),
        "returned": photos,
        "search_seconds": seconds,
        **metrics,
    }

    try:
        with EVALUATIONS.open("a", encoding="utf-8") as output:
            output.write(
                json.dumps(report, ensure_ascii=False) + "\n"
            )

    except OSError as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not save evaluation log: {exc}",
        )

    return report