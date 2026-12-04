"""Blinded clinician-study export, import, and agreement analysis."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score


CLINICIAN_RATING_FIELDS = [
    "factuality",
    "clinical_appropriateness",
    "language_inclusivity",
    "trustworthiness",
    "deployment_readiness",
]

REQUIRED_RESULT_FIELDS = [
    "item_id",
    "pair_id",
    "language",
    "task_type",
    "architecture",
    "retriever",
    "retrieval_setting",
    "query",
    "answer",
]

BLINDED_RATING_FIELDS = [
    "review_id",
    "language",
    "task_type",
    "clinical_question",
    "model_answer",
    "evidence",
    *CLINICIAN_RATING_FIELDS,
    "reviewer_id",
    "comments",
    "adjudication_status",
]

PRIVATE_KEY_FIELDS = [
    "review_id",
    "output_hash",
    "run_id",
    "item_id",
    "pair_id",
    "language",
    "task_type",
    "architecture",
    "retriever",
    "retrieval_setting",
]


def _timestamped(path: Path, timestamp: str) -> Path:
    return path.with_name(f"{path.stem}-{timestamp}{path.suffix}")


def _require_columns(frame: pd.DataFrame, fields: Iterable[str], label: str) -> None:
    missing = [field for field in fields if field not in frame.columns]
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")


def _balanced_stratified_sample(
    frame: pd.DataFrame,
    sample_size: int,
    strata: list[str],
    seed: int,
) -> pd.DataFrame:
    if sample_size < 1:
        raise ValueError("sample_size must be positive")
    if sample_size > len(frame):
        raise ValueError("sample_size cannot exceed the number of result rows")

    random = np.random.default_rng(seed)
    groups = [group.index.to_numpy() for _, group in frame.groupby(strata, dropna=False)]
    random.shuffle(groups)
    selected: list[int] = []

    while len(selected) < sample_size:
        progressed = False
        for indices in groups:
            available = np.setdiff1d(indices, np.asarray(selected), assume_unique=False)
            if available.size:
                selected.append(int(random.choice(available)))
                progressed = True
                if len(selected) == sample_size:
                    break
        if not progressed:
            break

    return frame.loc[selected].reset_index(drop=True)


def export_blinded_clinician_sample(
    results: pd.DataFrame,
    rating_path: str | Path,
    private_key_path: str | Path,
    sample_size: int,
    seed: int = 42,
) -> tuple[Path, Path]:
    """Export a balanced blind sheet and a separately stored re-identification key."""
    _require_columns(results, REQUIRED_RESULT_FIELDS, "results")
    sampled = _balanced_stratified_sample(
        results,
        sample_size,
        ["language", "task_type", "architecture", "retrieval_setting"],
        seed,
    )

    blinded_rows = []
    private_rows = []
    for position, row in sampled.iterrows():
        review_id = f"review-{position + 1:04d}"
        output_hash = hashlib.sha256(
            f"{row['item_id']}\0{row['answer']}".encode("utf-8")
        ).hexdigest()
        contexts = row.get("contexts", row.get("retrieved_chunk_ids", ""))
        if not isinstance(contexts, str):
            contexts = json.dumps(contexts, ensure_ascii=False)
        blinded_rows.append(
            {
                "review_id": review_id,
                "language": row["language"],
                "task_type": row["task_type"],
                "clinical_question": row["query"],
                "model_answer": row["answer"],
                "evidence": contexts,
                **{field: "" for field in CLINICIAN_RATING_FIELDS},
                "reviewer_id": "",
                "comments": "",
                "adjudication_status": "pending",
            }
        )
        private_rows.append(
            {
                "review_id": review_id,
                "output_hash": output_hash,
                "run_id": row.get("run_id", ""),
                "item_id": row["item_id"],
                "pair_id": row["pair_id"],
                "language": row["language"],
                "task_type": row["task_type"],
                "architecture": row["architecture"],
                "retriever": row["retriever"],
                "retrieval_setting": row["retrieval_setting"],
            }
        )

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    rating_destination = _timestamped(Path(rating_path), timestamp)
    key_destination = _timestamped(Path(private_key_path), timestamp)
    rating_destination.parent.mkdir(parents=True, exist_ok=True)
    key_destination.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(blinded_rows, columns=BLINDED_RATING_FIELDS).to_csv(
        rating_destination,
        index=False,
    )
    pd.DataFrame(private_rows, columns=PRIVATE_KEY_FIELDS).to_csv(
        key_destination,
        index=False,
    )
    print(f"Wrote {rating_destination} and {key_destination}")
    return rating_destination, key_destination


def load_clinician_ratings(path: str | Path) -> pd.DataFrame:
    """Load a completed rating sheet and enforce complete 1–5 ratings."""
    frame = pd.read_csv(path)
    _require_columns(
        frame,
        ["review_id", "reviewer_id", *CLINICIAN_RATING_FIELDS],
        "clinician ratings",
    )
    if frame["review_id"].isna().any() or frame["reviewer_id"].isna().any():
        raise ValueError("Every rating requires review_id and reviewer_id")
    for field in CLINICIAN_RATING_FIELDS:
        numeric = pd.to_numeric(frame[field], errors="coerce")
        if numeric.isna().any() or not numeric.between(1, 5).all():
            raise ValueError(f"{field} ratings must be complete integers from 1 to 5")
        if not np.equal(numeric, numeric.round()).all():
            raise ValueError(f"{field} ratings must be integers")
        frame[field] = numeric.astype(int)
    return frame


def inter_rater_agreement(ratings: pd.DataFrame) -> pd.DataFrame:
    """Compute mean pairwise quadratic-weighted Cohen kappa per rating field."""
    _require_columns(
        ratings,
        ["review_id", "reviewer_id", *CLINICIAN_RATING_FIELDS],
        "clinician ratings",
    )
    rows = []
    for field in CLINICIAN_RATING_FIELDS:
        wide = ratings.pivot(index="review_id", columns="reviewer_id", values=field)
        pair_scores = []
        for first, second in combinations(wide.columns, 2):
            paired = wide[[first, second]].dropna()
            if len(paired) >= 2:
                pair_scores.append(
                    cohen_kappa_score(
                        paired[first],
                        paired[second],
                        weights="quadratic",
                    )
                )
        rows.append(
            {
                "rating_field": field,
                "reviewer_pairs": len(pair_scores),
                "mean_weighted_kappa": (
                    float(np.nanmean(pair_scores)) if pair_scores else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def human_automated_agreement(
    ratings: pd.DataFrame,
    private_key: pd.DataFrame,
    automated_results: pd.DataFrame,
    metric_mapping: dict[str, str],
) -> pd.DataFrame:
    """Compute Spearman correlation between mean clinician and automated scores."""
    _require_columns(private_key, ["review_id", "run_id", "item_id"], "private key")
    _require_columns(automated_results, ["run_id", "item_id"], "automated results")
    clinician_means = ratings.groupby("review_id")[CLINICIAN_RATING_FIELDS].mean().reset_index()
    clinician_means = clinician_means.rename(
        columns={field: f"human__{field}" for field in CLINICIAN_RATING_FIELDS}
    )
    linked = clinician_means.merge(private_key, on="review_id", validate="one_to_one")
    automated_metric_fields = sorted(set(metric_mapping.values()))
    _require_columns(
        automated_results,
        automated_metric_fields,
        "automated results",
    )
    automated_subset = automated_results[
        ["run_id", "item_id", *automated_metric_fields]
    ].rename(columns={field: f"automated__{field}" for field in automated_metric_fields})
    linked = linked.merge(
        automated_subset,
        on=["run_id", "item_id"],
        validate="one_to_one",
    )
    rows = []
    for human_field, automated_field in metric_mapping.items():
        human_column = f"human__{human_field}"
        automated_column = f"automated__{automated_field}"
        _require_columns(linked, [human_column, automated_column], "linked agreement data")
        paired = linked[[human_column, automated_column]].dropna()
        correlation = (
            paired[human_column].corr(paired[automated_column], method="spearman")
            if len(paired) >= 2
            else np.nan
        )
        rows.append(
            {
                "human_metric": human_field,
                "automated_metric": automated_field,
                "paired_outputs": len(paired),
                "spearman_correlation": correlation,
            }
        )
    return pd.DataFrame(rows)
