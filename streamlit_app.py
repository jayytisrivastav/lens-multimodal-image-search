
import os
from typing import Any
from urllib.parse import quote

import requests
import streamlit as st

API_URL = os.getenv("LENS_API_URL", "http://127.0.0.1:8000").rstrip("/")
REQUEST_TIMEOUT = 600

st.set_page_config(
    page_title="Lens | Multimodal Image Search",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1400px;
    }
    .lens-subtitle {
        color: #68756f;
        margin-top: -0.5rem;
    }
    div[data-testid="stMetric"] {
        background: rgba(120, 150, 130, .08);
        padding: 12px;
        border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def api_get(path: str, timeout: int = 30) -> requests.Response:
    return requests.get(f"{API_URL}{path}", timeout=timeout)


def api_post(path: str, **kwargs) -> requests.Response:
    return requests.post(
        f"{API_URL}{path}",
        timeout=REQUEST_TIMEOUT,
        **kwargs,
    )


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_image(filename: str) -> bytes | None:
    try:
        response = api_get(
            f"/images/{quote(filename, safe='')}",
            timeout=30,
        )
        response.raise_for_status()
        return response.content
    except requests.RequestException:
        return None


@st.cache_data(ttl=10, show_spinner=False)
def fetch_health() -> dict[str, Any]:
    response = api_get("/health", timeout=10)
    response.raise_for_status()
    return response.json()


def show_api_error(response: requests.Response) -> None:
    try:
        detail = response.json().get("detail", response.text)
    except ValueError:
        detail = response.text

    st.error(f"API error ({response.status_code}): {detail}")


def render_results(data: dict[str, Any]) -> None:
    results = data.get("results", [])

    if not results:
        st.info(
            "No images matched. Try a lower minimum "
            "similarity or clear the tag filter."
        )
        return

    st.success(
        f"Retrieved {len(results)} result(s) in "
        f"{data.get('search_seconds', 0):.3f} seconds."
    )

    cols = st.columns(3)

    for index, result in enumerate(results):
        with cols[index % 3]:
            image = fetch_image(result["name"])

            if image:
                st.image(image, use_container_width=True)
            else:
                st.warning(f"Could not load {result['name']}")

            score = float(result.get("score", 0.0))

            st.markdown(
                f"**MATCH {index + 1:02d}** "
                f"· Similarity `{score:.3f}`"
            )

            st.caption(result["name"])

            manual = result.get("manual_tags", []) or []
            automatic = result.get("auto_tags", []) or []

            if isinstance(manual, str):
                manual = [manual]

            if isinstance(automatic, str):
                automatic = [automatic]

            st.caption(
                "Manual: " +
                (", ".join(manual) if manual else "None")
            )

            st.caption(
                "AI suggestions: " +
                (", ".join(automatic) if automatic else "None")
            )


def filter_controls(
    prefix: str,
) -> tuple[int, float, str, str]:

    with st.expander("Filters and result settings"):
        c1, c2 = st.columns(2)

        with c1:
            limit = st.number_input(
                "Maximum results",
                min_value=1,
                max_value=20,
                value=5,
                step=1,
                key=f"{prefix}_limit",
            )

            tag = st.text_input(
                "Exact tag",
                value="",
                key=f"{prefix}_tag",
            ).strip()

        with c2:
            minimum = st.slider(
                "Minimum similarity",
                min_value=-1.0,
                max_value=1.0,
                value=-1.0,
                step=0.01,
                key=f"{prefix}_minimum",
            )

            source_label = st.selectbox(
                "Tag source",
                ["Manual tags", "AI suggestions"],
                key=f"{prefix}_source",
            )

    source = (
        "manual"
        if source_label == "Manual tags"
        else "auto"
    )

    return int(limit), float(minimum), tag, source


# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

st.title("🔎 Lens Multimodal Image Search")

st.markdown(
    '<p class="lens-subtitle">'
    'Search your image collection using natural language, '
    'a reference image, or both — powered by Jina CLIP v2 '
    'and Qdrant.'
    '</p>',
    unsafe_allow_html=True,
)


# --------------------------------------------------
# SIDEBAR: BACKEND STATUS
# --------------------------------------------------

with st.sidebar:

    st.subheader("System status")
    st.caption(f"API endpoint: {API_URL}")

    if st.button(
        "Refresh API status",
        use_container_width=True,
    ):
        fetch_health.clear()

    try:
        health = fetch_health()

        st.success("FastAPI connected")

        st.metric(
            "Indexed images",
            health.get("indexed_images", 0),
        )

        st.caption(
            f"Model: {health.get('model', 'Unknown')}"
        )

        st.caption(
            f"Embedding dimensions: "
            f"{health.get('dimensions', 'Unknown')}"
        )

        if not health.get("collection_exists", False):
            st.warning(
                "The Qdrant collection does not exist yet."
            )

    except requests.RequestException as exc:

        st.error(
            "FastAPI is not reachable. "
            "Start the backend first."
        )

        st.caption(str(exc))

    st.divider()

    st.caption(
        "Backend: FastAPI · Embeddings: Jina CLIP v2 "
        "· Vector DB: Qdrant"
    )


# --------------------------------------------------
# APPLICATION TABS
# --------------------------------------------------

tab_text, tab_image, tab_upload, tab_evaluate = st.tabs(
    [
        "Text search",
        "Image / combined search",
        "Upload image",
        "Evaluate",
    ]
)


# ==================================================
# TAB 1: TEXT-TO-IMAGE SEARCH
# ==================================================

with tab_text:

    st.subheader("Text-to-image search")

    query = st.text_input(
        "Describe the image you want to find",
        placeholder="e.g. a golden retriever playing in a park",
        key="text_query",
    )

    limit, minimum, tag, source = filter_controls("text")

    if st.button(
        "Search images",
        type="primary",
        key="run_text_search",
    ):

        if not query.strip():

            st.warning("Enter a search description first.")

        else:

            payload = {
                "query": query.strip(),
                "limit": limit,
                "minimum": minimum,
                "tag": tag,
                "source": source,
            }

            try:

                with st.spinner(
                    "Searching your image collection..."
                ):

                    response = api_post(
                        "/search/text",
                        json=payload,
                    )

                if response.ok:

                    st.session_state["text_search_results"] = (
                        response.json()
                    )

                else:

                    show_api_error(response)

            except requests.RequestException as exc:

                st.error(
                    f"Could not connect to the API: {exc}"
                )

    if "text_search_results" in st.session_state:

        render_results(
            st.session_state["text_search_results"]
        )


# ==================================================
# TAB 2: IMAGE-TO-IMAGE / COMBINED SEARCH
# ==================================================

with tab_image:

    st.subheader(
        "Image-to-image and combined search"
    )

    reference = st.file_uploader(
        "Upload a reference image",
        type=["jpg", "jpeg", "png"],
        key="reference_image",
    )

    description = st.text_input(
        "Optional text description",
        placeholder=(
            "e.g. similar composition, "
            "but with a beach background"
        ),
        key="image_description",
    )

    st.caption(
        "Leave the description blank for image-to-image "
        "search. Add text to combine image and text signals."
    )

    limit, minimum, tag, source = filter_controls("image")

    if st.button(
        "Search using reference image",
        type="primary",
        key="run_image_search",
    ):

        if reference is None:

            st.warning("Upload a reference image first.")

        else:

            files = {
                "reference": (
                    reference.name,
                    reference.getvalue(),
                    reference.type or "application/octet-stream",
                )
            }

            data = {
                "description": description.strip(),
                "limit": str(limit),
                "minimum": str(minimum),
                "tag": tag,
                "source": source,
            }

            try:

                with st.spinner(
                    "Encoding the reference image and searching..."
                ):

                    response = api_post(
                        "/search/image",
                        files=files,
                        data=data,
                    )

                if response.ok:

                    st.session_state["image_search_results"] = (
                        response.json()
                    )

                else:

                    show_api_error(response)

            except requests.RequestException as exc:

                st.error(
                    f"Could not connect to the API: {exc}"
                )

    if "image_search_results" in st.session_state:

        render_results(
            st.session_state["image_search_results"]
        )


# ==================================================
# TAB 3: IMAGE UPLOAD AND INDEXING
# ==================================================

with tab_upload:

    st.subheader(
        "Add an image to the searchable collection"
    )

    upload = st.file_uploader(
        "Choose a JPG or PNG image to index",
        type=["jpg", "jpeg", "png"],
        key="new_image_upload",
    )

    manual_tags = st.text_input(
        "Manual tags (comma-separated)",
        placeholder="e.g. dog, outdoor, park",
        key="upload_manual_tags",
    )

    auto_tags = st.checkbox(
        "Generate AI-suggested tags",
        value=True,
        key="upload_auto_tags",
    )

    if upload is not None:

        st.image(
            upload,
            caption=upload.name,
            width=260,
        )

    if st.button(
        "Upload and index image",
        type="primary",
        key="run_upload",
    ):

        if upload is None:

            st.warning("Choose an image before uploading.")

        else:

            files = {
                "picture": (
                    upload.name,
                    upload.getvalue(),
                    upload.type or "application/octet-stream",
                )
            }

            data = {
                "tags": manual_tags,
                "auto_tags": str(auto_tags).lower(),
            }

            try:

                with st.spinner(
                    "Generating embedding and indexing image in Qdrant..."
                ):

                    response = api_post(
                        "/upload",
                        files=files,
                        data=data,
                    )

                if response.ok:

                    result = response.json()

                    st.success(
                        result.get(
                            "message",
                            "Image indexed successfully.",
                        )
                    )

                    st.write(
                        "**Filename:**",
                        result.get("filename", ""),
                    )

                    st.write(
                        "**Manual tags:**",
                        ", ".join(
                            result.get("manual_tags", [])
                        ) or "None",
                    )

                    st.write(
                        "**AI suggestions:**",
                        ", ".join(
                            result.get("auto_tags", [])
                        ) or "None",
                    )

                    fetch_image.clear()
                    fetch_health.clear()

                else:

                    show_api_error(response)

            except requests.RequestException as exc:

                st.error(
                    f"Could not connect to the API: {exc}"
                )


# ==================================================
# TAB 4: RETRIEVAL EVALUATION
# ==================================================

with tab_evaluate:

    st.subheader("Retrieval evaluation")

    st.write(
        "Load the indexed image gallery, mark images "
        "relevant to a text query, and calculate "
        "Precision@5, Recall@5, and AP@5."
    )

    if st.button(
        "Load / refresh evaluation gallery",
        key="load_eval_gallery",
    ):

        try:

            with st.spinner("Loading indexed images..."):

                response = api_get(
                    "/evaluation/catalog",
                    timeout=60,
                )

            if response.ok:

                catalog_data = response.json()

                st.session_state["evaluation_catalog"] = (
                    catalog_data["catalog"]
                )

                st.session_state["evaluation_catalog_token"] = (
                    catalog_data["catalog_token"]
                )

                st.success(
                    f"Loaded {catalog_data['count']} indexed images."
                )

            else:

                show_api_error(response)

        except requests.RequestException as exc:

            st.error(
                f"Could not load the evaluation gallery: {exc}"
            )

    catalog = st.session_state.get(
        "evaluation_catalog",
        [],
    )

    catalog_token = st.session_state.get(
        "evaluation_catalog_token",
        "",
    )

    if catalog:

        st.info(
            f"Gallery contains {len(catalog)} images. "
            "Select the images relevant to your query."
        )

        gallery_cols = st.columns(4)

        for index, filename in enumerate(catalog):

            with gallery_cols[index % 4]:

                image = fetch_image(filename)

                if image:

                    st.image(
                        image,
                        use_container_width=True,
                    )

                else:

                    st.warning(
                        f"Could not load {filename}"
                    )

                st.caption(filename)

                st.checkbox(
                    "Relevant",
                    key=(
                        f"eval_{catalog_token[:10]}_"
                        f"{filename}"
                    ),
                )

        evaluation_query = st.text_input(
            "Evaluation query",
            placeholder="e.g. a red car parked on a street",
            key="evaluation_query",
        )

        if st.button(
            "Run evaluation",
            type="primary",
            key="run_evaluation",
        ):

            selected = [
                filename
                for filename in catalog
                if st.session_state.get(
                    f"eval_{catalog_token[:10]}_{filename}",
                    False,
                )
            ]

            if not evaluation_query.strip():

                st.warning(
                    "Enter an evaluation query first."
                )

            elif not selected:

                st.warning(
                    "Mark at least one relevant image in the gallery."
                )

            else:

                payload = {
                    "query": evaluation_query.strip(),
                    "relevant": selected,
                    "catalog_token": catalog_token,
                }

                try:

                    with st.spinner(
                        "Running retrieval evaluation..."
                    ):

                        response = api_post(
                            "/evaluation/run",
                            json=payload,
                        )

                    if response.ok:

                        report = response.json()

                        st.session_state["latest_evaluation"] = (
                            report
                        )

                    else:

                        show_api_error(response)

                except requests.RequestException as exc:

                    st.error(
                        f"Could not run evaluation: {exc}"
                    )

        report = st.session_state.get(
            "latest_evaluation"
        )

        if report:

            st.divider()

            st.markdown("### Evaluation results")

            metric_cols = st.columns(4)

            metric_cols[0].metric(
                "Precision@5",
                f"{report.get('precision_at_5', 0):.3f}",
            )

            metric_cols[1].metric(
                "Recall@5",
                f"{report.get('recall_at_5', 0):.3f}",
            )

            metric_cols[2].metric(
                "AP@5",
                f"{report.get('ap_at_5', 0):.3f}",
            )

            metric_cols[3].metric(
                "Relevant hits",
                report.get("hits", 0),
            )

            st.caption(
                "Search latency: "
                f"{report.get('search_seconds', 0):.4f} seconds"
            )

            st.caption(
                "Evaluation has been appended to evaluations.jsonl."
            )

            returned = report.get("returned", [])

            if returned:

                st.markdown("### Retrieved images")

                render_results(
                    {
                        "results": returned,
                        "search_seconds": report.get(
                            "search_seconds",
                            0,
                        ),
                    }
                )

    else:

        st.info(
            "Click **Load / refresh evaluation gallery** to begin."
        )


# --------------------------------------------------
# APPLICATION FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Lens Multimodal Image Search · "
    "FastAPI + Streamlit · Jina CLIP v2 · Qdrant"
)
