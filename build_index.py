
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from PIL import Image, ImageOps
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

PROJECT = Path(__file__).resolve().parent
IMAGES = PROJECT / "images"
STORE = PROJECT / "image_store"

COLLECTION = "images"
DIMENSIONS = 1024
TAG_THRESHOLD = 0.22
MAX_TAGS = 3

TAG_LABELS = (
    "car", "truck", "bus", "motorcycle", "bicycle", "airplane", "boat",
    "butterfly", "snake", "bird", "dog", "cat", "horse", "fish",
    "flower", "tree", "forest", "lake", "river", "beach", "mountain",
    "building", "street", "bridge", "food", "fruit", "book", "computer",
    "phone", "chair", "table", "person", "shoe", "bag", "watch",
)


def main():
    if not IMAGES.is_dir():
        raise SystemExit("Create the images folder first.")

    photos = sorted(
        p for p in IMAGES.iterdir()
        if p.is_file()
        and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    if not photos:
        raise SystemExit("No JPG, JPEG or PNG images found.")

    print(f"Found {len(photos)} images.")
    print("Loading Jina CLIP v2 on CPU...")

    model = SentenceTransformer(
        "jinaai/jina-clip-v2",
        trust_remote_code=True,
        truncate_dim=DIMENSIONS,
        device="cpu",
    )

    print("Generating embeddings for tag labels...")

    tag_vectors = model.encode(
        ["A photo of a " + label for label in TAG_LABELS],
        normalize_embeddings=True,
        batch_size=8,
    )

    client = QdrantClient(path=str(STORE))

    try:
        if not client.collection_exists(COLLECTION):
            client.create_collection(
                collection_name=COLLECTION,
                vectors_config=models.VectorParams(
                    size=DIMENSIONS,
                    distance=models.Distance.COSINE,
                ),
            )

        for index, photo in enumerate(photos, start=1):

            with Image.open(photo) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")

            image_vector = model.encode(
                [image],
                normalize_embeddings=True,
            )[0]

            # Calculate similarity between image and tag embeddings.
            scores = tag_vectors @ image_vector

            # Rank labels by similarity.
            ranked_indices = sorted(
                range(len(TAG_LABELS)),
                key=lambda i: float(scores[i]),
                reverse=True,
            )

            # Keep only sufficiently relevant tags.
            automatic_tags = [
                TAG_LABELS[i]
                for i in ranked_indices
                if float(scores[i]) >= TAG_THRESHOLD
            ][:MAX_TAGS]

            relative_path = photo.relative_to(PROJECT).as_posix()

            point_id = str(
                uuid5(NAMESPACE_URL, relative_path)
            )

            # Preserve existing manual tags.
            previous = client.retrieve(
                collection_name=COLLECTION,
                ids=[point_id],
                with_payload=True,
            )

            old_payload = (
                previous[0].payload or {}
                if previous else {}
            )

            manual_tags = old_payload.get(
                "manual_tags",
                old_payload.get("tags", [])
            )

            if isinstance(manual_tags, str):
                manual_tags = [manual_tags]

            manual_tags = sorted({
                str(tag).strip().casefold()
                for tag in manual_tags
                if str(tag).strip()
            })

            payload = dict(old_payload)

            payload.update({
                "path": relative_path,
                "tags": manual_tags,
                "manual_tags": manual_tags,
                "auto_tags": automatic_tags,
            })

            point = models.PointStruct(
                id=point_id,
                vector=image_vector.tolist(),
                payload=payload,
            )

            client.upsert(
                collection_name=COLLECTION,
                points=[point],
                wait=True,
            )

            print(
                f"[{index}/{len(photos)}] {photo.name} "
                f"| AI tags: {', '.join(automatic_tags) or 'None'}"
            )

        total = client.count(
            collection_name=COLLECTION,
            exact=True,
        ).count

        print("\nINDEXING AND TAGGING COMPLETE")
        print(f"Images in Qdrant: {total}")

    finally:
        client.close()


if __name__ == "__main__":
    main()
