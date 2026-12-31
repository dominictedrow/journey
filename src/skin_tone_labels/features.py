"""Frozen image features for the classifier that exists to be audited.

Three deliberately ordinary backbones, so no conclusion in this repo rests on one model
(D-001). None of them is fine-tuned and none of them ever sees a skin-tone label.

Two caches, both under the gitignored ``data/``:

``data/images/``
    Each SCIN image downloaded once, resized to a 256-pixel short side and saved as JPEG.
    About 6,500 files and a few hundred megabytes, against 6.5 GB of original PNGs. A second
    backbone re-reads this instead of re-downloading the bucket.
``data/features_<backbone>.parquet``
    One row per **case**, the mean of that case's image embeddings. The case is the unit of
    analysis everywhere downstream, because a case holds up to three images and resampling or
    splitting on images would leak between folds and break the bootstrap (S05 hunts for this).

Run it through the queue, since it loads a model:

    conda run --no-capture-output -n ceo_stim python scripts/heavy.py \\
        python -m skin_tone_labels.features --backbone resnet50
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .load import BASE_URL, data_dir, load_cases
from .targets import load_split

#: Short side the cached JPEGs are resized to. 256 leaves room for a 224 centre crop.
CACHE_SHORT_SIDE = 256
CACHE_QUALITY = 90

IMAGE_COLUMNS = ("image_1_path", "image_2_path", "image_3_path")


@dataclass(frozen=True)
class Backbone:
    """How to load one frozen feature extractor and what it produces."""

    name: str
    source: str
    dimension: int
    note: str


BACKBONES: dict[str, Backbone] = {
    "resnet50": Backbone(
        name="resnet50",
        source="torchvision/resnet50.IMAGENET1K_V2",
        dimension=2048,
        note="ImageNet supervised CNN. What most published dermatology classifiers used.",
    ),
    "clip-vit-b32": Backbone(
        name="clip-vit-b32",
        source="openai/clip-vit-base-patch32",
        dimension=512,
        note="Language-supervised ViT. What a team would reach for today.",
    ),
    "dinov2-small": Backbone(
        name="dinov2-small",
        source="facebook/dinov2-small",
        dimension=384,
        note="Self-supervised ViT, no labels at all during pretraining.",
    ),
}


def images_dir(root: Path | None = None) -> Path:
    return (data_dir() if root is None else root) / "images"


def features_path(backbone: str, *, root: Path | None = None) -> Path:
    return (data_dir() if root is None else root) / f"features_{backbone}.parquet"


def image_manifest(case_ids: pd.Index | None = None, *, root: Path | None = None) -> pd.DataFrame:
    """Every image belonging to the given cases: ``case_id``, ``image_index``, ``path``."""
    cases = load_cases(root=root).set_index("case_id")
    if case_ids is not None:
        cases = cases.loc[cases.index.intersection(pd.Index(case_ids).astype(str))]
    rows = []
    for index, column in enumerate(IMAGE_COLUMNS, start=1):
        present = cases[column].astype("string").str.strip()
        present = present[present.ne("") & present.notna()]
        rows.append(
            pd.DataFrame(
                {"case_id": present.index.astype(str), "image_index": index, "path": present.values}
            )
        )
    manifest = pd.concat(rows, ignore_index=True).sort_values(["case_id", "image_index"])
    return manifest.reset_index(drop=True)


def cached_image_path(case_id: str, image_index: int, *, root: Path | None = None) -> Path:
    return images_dir(root) / f"{case_id}_{image_index}.jpg"


def _download_and_resize(row: tuple[str, int, str], root: Path | None) -> tuple[str, bool]:
    """Fetch one image, shrink it, write a JPEG. Returns ``(case_id, newly_written)``."""
    import httpx
    from PIL import Image

    case_id, image_index, path = row
    target = cached_image_path(case_id, image_index, root=root)
    if target.exists():
        return (case_id, False)

    response = httpx.get(BASE_URL + path, timeout=120.0, follow_redirects=True)
    response.raise_for_status()

    from io import BytesIO

    with Image.open(BytesIO(response.content)) as image:
        image = image.convert("RGB")
        scale = CACHE_SHORT_SIDE / min(image.size)
        if scale < 1.0:
            image = image.resize(
                (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
                Image.LANCZOS,
            )
        partial = target.with_suffix(".jpg.part")
        image.save(partial, "JPEG", quality=CACHE_QUALITY)
    partial.replace(target)
    return (case_id, True)


def cache_images(
    manifest: pd.DataFrame, *, root: Path | None = None, workers: int = 12
) -> dict[str, int]:
    """Download and shrink every image in ``manifest`` that is not already cached.

    Parallel over the network only; the resize is cheap and the originals are never kept, so
    peak memory is roughly ``workers`` decoded images.
    """
    images_dir(root).mkdir(parents=True, exist_ok=True)
    rows = list(manifest[["case_id", "image_index", "path"]].itertuples(index=False, name=None))
    written = skipped = failed = 0
    failures: list[str] = []

    import httpx
    from PIL import UnidentifiedImageError

    # SCIN ships one missing image and 15 duplicates (RESEARCH section 5), so a handful of
    # failures is expected and must not cost the other 6,500 downloads. Anything other than a
    # transport error or an undecodable file is a bug and is left to propagate.
    recoverable = (httpx.HTTPError, UnidentifiedImageError, OSError)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_download_and_resize, row, root): row for row in rows}
        for done, future in enumerate(futures, start=1):
            try:
                _, is_new = future.result()
                written += int(is_new)
                skipped += int(not is_new)
            except recoverable as error:
                failed += 1
                if len(failures) < 10:
                    failures.append(f"{futures[future][2]}: {type(error).__name__} {error}")
            if done % 500 == 0:
                print(f"  {done}/{len(rows)} images ({written} new, {failed} failed)", flush=True)

    if failures:
        print("first failures:", *failures, sep="\n  ", file=sys.stderr)
    return {"written": written, "skipped": skipped, "failed": failed, "total": len(rows)}


def _load_backbone(name: str):
    """Return ``(embed_batch, preprocess)`` for one backbone. Loads weights; call it once."""
    import torch

    torch.set_grad_enabled(False)
    backbone = BACKBONES[name]

    if name == "resnet50":
        from torchvision import transforms
        from torchvision.models import ResNet50_Weights, resnet50

        weights = ResNet50_Weights.IMAGENET1K_V2
        model = resnet50(weights=weights).eval()
        model.fc = torch.nn.Identity()
        preprocess = transforms.Compose(
            [
                transforms.Resize(232),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )

        def embed(batch: torch.Tensor) -> np.ndarray:
            return model(batch).numpy()

        return embed, preprocess

    from transformers import AutoImageProcessor, AutoModel

    processor = AutoImageProcessor.from_pretrained(backbone.source)
    model = AutoModel.from_pretrained(backbone.source).eval()

    def preprocess(image):
        return processor(images=image, return_tensors="pt")["pixel_values"][0]

    if name == "clip-vit-b32":

        def embed(batch: torch.Tensor) -> np.ndarray:
            # transformers 5.x returns an output object here, not a tensor, and its
            # pooler_output is the 512-d *projected* embedding -- the same value as
            # visual_projection(vision_model(...).pooler_output). last_hidden_state would
            # give the 768-d pre-projection tokens instead: the wrong feature, and one that
            # looks perfectly healthy. The dimension check in extract() catches that.
            return model.get_image_features(pixel_values=batch).pooler_output.numpy()

    else:

        def embed(batch: torch.Tensor) -> np.ndarray:
            # DINOv2's CLS token, the standard frozen-feature choice for linear probes.
            return model(pixel_values=batch).last_hidden_state[:, 0].numpy()

    return embed, preprocess


def _batches(items: list, size: int) -> Iterator[list]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def extract(
    backbone: str,
    manifest: pd.DataFrame,
    *,
    root: Path | None = None,
    batch_size: int = 16,
) -> pd.DataFrame:
    """Embed every cached image, then mean-pool to one row per case.

    Mean-pooling is the plainest possible choice and is made before any split or metric, so
    it cannot be tuned against a result. Cases differ in how many images they contribute
    (1,948 have one, 796 two, 2,289 three); the pooled vector hides that, so
    ``n_images`` is carried alongside for S04 to check it does not correlate with tone.
    """
    if backbone not in BACKBONES:
        raise KeyError(f"unknown backbone {backbone!r}; expected one of {sorted(BACKBONES)}")
    import torch
    from PIL import Image

    available = [
        row
        for row in manifest[["case_id", "image_index"]].itertuples(index=False, name=None)
        if cached_image_path(row[0], row[1], root=root).exists()
    ]
    if not available:
        raise FileNotFoundError("no cached images; run cache_images() first")

    embed, preprocess = _load_backbone(backbone)
    vectors: list[np.ndarray] = []
    owners: list[str] = []

    for position, batch in enumerate(_batches(available, batch_size), start=1):
        tensors = []
        for case_id, image_index in batch:
            with Image.open(cached_image_path(case_id, image_index, root=root)) as image:
                tensors.append(preprocess(image.convert("RGB")))
            owners.append(case_id)
        vectors.append(embed(torch.stack(tensors)))
        if position % 25 == 0:
            print(f"  embedded {position * batch_size}/{len(available)} images", flush=True)

    stacked = np.vstack(vectors).astype(np.float32)
    expected = BACKBONES[backbone].dimension
    if stacked.shape[1] != expected:
        raise AssertionError(
            f"{backbone} produced {stacked.shape[1]}-d features, expected {expected}. A "
            "library version has changed which layer is returned; fix _load_backbone rather "
            "than updating the expected dimension."
        )
    if not np.isfinite(stacked).all():
        raise AssertionError(f"{backbone} produced non-finite features")
    frame = pd.DataFrame(stacked, index=pd.Index(owners, name="case_id"))
    frame.columns = [f"f{i:04d}" for i in range(stacked.shape[1])]
    pooled = frame.groupby(level="case_id").mean()
    pooled.insert(0, "n_images", frame.groupby(level="case_id").size())
    return pooled.reset_index()


def load_features(backbone: str, *, root: Path | None = None) -> pd.DataFrame:
    path = features_path(backbone, root=root)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run: python -m skin_tone_labels.features --backbone {backbone}"
        )
    frame = pd.read_parquet(path)
    return frame.set_index(frame["case_id"].astype("string"), drop=False)


def feature_columns(frame: pd.DataFrame) -> list[str]:
    return [column for column in frame.columns if column.startswith("f") and column[1:].isdigit()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=sorted(BACKBONES), help="omit to only cache images")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, help="first N cases only, for a smoke run")
    args = parser.parse_args(argv)

    split = load_split()
    case_ids = split.index[: args.limit] if args.limit else split.index
    manifest = image_manifest(case_ids)
    print(f"{len(case_ids)} cases, {len(manifest)} images")

    summary = cache_images(manifest, workers=args.workers)
    print("image cache:", summary)
    if summary["failed"]:
        print(f"WARNING: {summary['failed']} images failed to download", file=sys.stderr)

    if not args.backbone:
        return 0

    print(f"extracting {args.backbone} ({BACKBONES[args.backbone].note})")
    pooled = extract(args.backbone, manifest, batch_size=args.batch_size)
    path = features_path(args.backbone)
    pooled.to_parquet(path, index=False)
    print(f"wrote {path} {pooled.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
