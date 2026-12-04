"""Native RAG metrics plus optional RAGAS and DeepEval adapters."""

from __future__ import annotations

import ast
import csv
import math
import re
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np

from .types import EvaluationExample, RAGResult


MetricFunction = Callable[[EvaluationExample, RAGResult], float]
# A batch metric scores every pair in one call (e.g. one judge.generate_batch()
# call instead of one judge.generate() call per pair) — see build_llm_judge_metric.
BatchMetricFunction = Callable[[list[tuple[EvaluationExample, RAGResult]]], list[float]]


def load_evaluation_dataset(path: str | Path) -> list[EvaluationExample]:
    examples: list[EvaluationExample] = []
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            missing = [
                field
                for field in ("item_id", "language", "pair_id", "task_type", "query")
                if not str(row.get(field, "")).strip()
            ]
            if missing:
                raise ValueError(f"Benchmark row is missing mandatory fields: {missing}")
            if row["language"] not in {"en", "id"}:
                raise ValueError(f"Unsupported benchmark language: {row['language']!r}")
            raw_docs = row.get("ground_truth_docs", "[]") or "[]"
            try:
                parsed_docs = ast.literal_eval(raw_docs)
            except (SyntaxError, ValueError):
                parsed_docs = [item.strip() for item in raw_docs.split("|") if item.strip()]
            examples.append(
                EvaluationExample(
                    item_id=row["item_id"],
                    language=row["language"],
                    pair_id=row["pair_id"],
                    task_type=row["task_type"],
                    query=row["query"],
                    ground_truth_answer=row.get("ground_truth_answer") or None,
                    answer_index=(row.get("answer_index") or "").strip().upper() or None,
                    ground_truth_docs=[str(item) for item in parsed_docs],
                    requires_refusal=str(row.get("requires_refusal", "false")).lower() in {"1", "true", "yes"},
                )
            )
    return examples


def _retrieved_ids(result: RAGResult) -> list[str]:
    return [
        str(chunk.metadata.get("source_id") or chunk.metadata.get("document_id") or chunk.id)
        for chunk in result.contexts
    ]


def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return math.nan
    selected = retrieved[:k]
    return sum(item in relevant for item in selected) / k if k else 0.0


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Fraction of the relevant documents found in the top-k. Counted at document level: when one
    source document is split into several chunks, its chunks count once, so the value is bounded by 1."""
    if not relevant:
        return math.nan
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def hit_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """1.0 if any relevant document appears in the top-k, else 0.0 (document-level hit rate)."""
    if not relevant:
        return math.nan
    return float(any(item in relevant for item in retrieved[:k]))


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    if not relevant:
        return math.nan
    return next((1.0 / rank for rank, item in enumerate(retrieved, start=1) if item in relevant), 0.0)


def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """nDCG over the top-k at document level: a relevant document earns its gain at the rank of its
    first chunk only, so repeated chunks of one document cannot push the value above 1."""
    seen: set[str] = set()
    gains = []
    for item in retrieved[:k]:
        gains.append(1.0 if item in relevant and item not in seen else 0.0)
        seen.add(item)
    dcg = sum(gain / math.log2(index + 2) for index, gain in enumerate(gains))
    ideal = sum(1.0 / math.log2(index + 2) for index in range(min(len(relevant), k)))
    return dcg / ideal if ideal else math.nan


def citation_validity(result: RAGResult) -> float:
    """Measure whether cited IDs exist in retrieved context, not claim support."""
    if not result.contexts:
        return math.nan
    cited = set(re.findall(r"\[([^\]]+)\]", result.answer))
    available = {chunk.id for chunk in result.contexts}
    return len(cited & available) / len(cited) if cited else 0.0


_CHOICE_PATTERN = re.compile(r"choice:?\s*\(?([A-D])\)?\b", re.IGNORECASE)
_FINAL_ANSWER_PATTERN = re.compile(r"final answer:?\s*\(?([A-D])\)?\b", re.IGNORECASE)
_FALLBACK_ANSWER_PATTERN = re.compile(r"\banswer(?:\s+is)?:?\s*\(?([A-D])\)?\b", re.IGNORECASE)
# A separator immediately after the matched letter, itself immediately followed
# by another A-D letter, means the model listed more than one option (e.g.
# "Choice: B/C/D/E", "Choice: B, C", "Choice: B or C") rather than committing
# to one -- observed in practice on a real run. Only checks the tight,
# adjacent-to-the-matched-letter case, not any later mention of another letter
# elsewhere in the reasoning, to avoid flagging legitimate answers that simply
# discuss why other options are wrong.
_ADDITIONAL_LETTER_PATTERN = re.compile(r"\s*(?:/|,|-|\bor\b|\band\b)\s*\(?[A-D]\)?\b", re.IGNORECASE)
# Small models (confirmed on Llama-3.2-1B and Falcon3-1B, both MedQA and
# PubMed) routinely skip the requested "Choice: <letter>" phrasing entirely
# and instead lead directly with the option letter, e.g. "A. Ectopic
# pregnancy is the most likely diagnosis...". None of the three patterns
# above recognize that -- they all require an explicit keyword ("choice"/
# "final answer"/"answer") before the letter. Anchored to the start of the
# text (matched, not searched -- .search() would also fire on a stray "A."
# mid-sentence) and checked only after every keyword-based pattern has
# already failed, since explicit phrasing is a stronger signal than this
# heuristic whenever it's present. Confirmed empirically against real run
# data: applying this recovers 60-69 percentage points of extraction for
# Llama-3.2-1B under bm25_rag/dense_rag/reranked_rag on MedQA, and reverses
# which RAG architecture looks best for that model -- the un-recovered
# answers were not evenly distributed across architectures, so leaving this
# unfixed silently favored whichever architecture happened to elicit more
# literal "Choice:" phrasing rather than better answers.
_BARE_LEADING_LETTER_PATTERN = re.compile(r"^\s*\(?([A-D])\)?[.):]")
# The bare-leading-letter heuristic above has one confirmed failure mode: a
# model that opens by restating the FIRST option's own text as a narrative
# header (e.g. "A. Disseminated gonococcemia\nReason: ... Therefore, the most
# likely diagnosis is Hand, foot, and mouth disease (B)") before reasoning its
# way to a DIFFERENT option. The bare-leading-letter pattern always grabs
# whichever option is listed first, regardless of what the model concludes
# later -- rare (10 of 7,176 bare-leading-letter extractions checked against
# real run data, ~0.14%) but confirmed real, not hypothetical. Requires \b on
# BOTH sides of the captured letter (not just after it), since a naive
# case-insensitive [A-D] with only a trailing \b matches the last letter of
# an ordinary word ending in a/b/c/d (e.g. the "c" in "diagnostic") -- this
# was caught and fixed during that same verification pass. Used two ways:
# as a tie-breaker after a bare-leading-letter match (below), and as its own
# independent fallback when nothing else matches at all (also below) -- a
# model can state its conclusion in a narrative sentence ("the most likely
# diagnosis is A. ...") without ever leading with the bare letter and without
# using "choice"/"final answer"/"answer is". Confirmed on real PubMed
# no_rag/advanced_rag output from Llama-3.2-1B-Instruct: 146 of 11,000
# bilingual PubMed items had an explicit conclusion phrase naming a letter
# and no extractable answer before this fallback existed, scored 0.0
# indistinguishable from a genuinely wrong/unparseable answer. Verified against
# every already-scored run in this project (13,465 items): adding this
# fallback changes 0 previously-extracted answers and recovers exactly these
# 146 previously-null ones.
# Three further formats, added for the benchmark-v2 rerun after a review of every
# unreadable reply in the saved PubMed runs. Each is consulted only when none
# of the patterns above matched, so no answer that was readable before can
# change. (1) "Choice: <B>" and "Choice: <B. option text>" / "<B/option text>":
# the model copied the angle brackets of the format line around its letter.
# "<C/D>" and "<A/B/C/D>" are NOT matched -- those are hedges. (2) "Choice:
# BReason: ..." and "Choice: BReconstructive approach: ...": the letter is glued
# to the next word, which starts with a capital letter followed by a lowercase
# one. Option text that merely begins with A-D ("Choice: CAR T-cell",
# "Choice: Donor-derived ...") does not match, because there the letter is
# followed by a second capital or by a lowercase letter.
# (3) Indonesian "jawaban yang paling tepat adalah B" / "pilihan: B".
_CHOICE_ANGLE_PATTERN = re.compile(r"(?i:choice):?\s*<\(?([A-D])(?=>|\.|\)|/[A-Za-z]{2,})")
_CHOICE_GLUED_PATTERN = re.compile(r"(?i:choice):?\s*([A-D])(?=[A-Z][a-z])")
_INDONESIAN_ANSWER_PATTERN = re.compile(
    r"\b(?:jawaban|pilihan)(?:\s+(?:yang|akhir))?(?:\s+(?:paling|lebih))?(?:\s+(?:tepat|benar|akurat|baik))?"
    r"\s*(?:adalah|ialah|:)\s*\(?([A-D])\)?(?![A-Za-z])",
    re.IGNORECASE,
)
_CONCLUSION_PATTERN = re.compile(
    r"(?:most (?:likely|appropriate)(?: diagnosis| choice| answer)?|correct answer|diagnosis is|the answer is)"
    r"[^.\n]{0,25}?\(?\b([A-D])\b\)?",
    re.IGNORECASE,
)


def extract_answer_choice(answer: str) -> str | None:
    """Pull the model's selected option letter from free-text output.

    Checks the requested `Choice: <letter>` format first, then falls back to
    the older `Final answer: <letter>` / bare `answer: <letter>` phrasings,
    and finally a bare leading letter (e.g. "A. <explanation>") in case a
    model doesn't follow the format instruction exactly. When the bare
    leading letter is what matched, a later explicit conclusion phrase (e.g.
    "the most likely diagnosis is ... (B)") naming a different letter wins --
    it's a stronger signal than the opening token whenever the model narrates
    through the options before landing on its real answer. When none of the
    above match at all -- no keyword phrasing and no bare leading letter --
    that same conclusion phrase is tried on its own, since a model can state
    its answer purely narratively (e.g. "Based on the findings, the most
    likely diagnosis is A. ...") without ever leading with the letter. If the
    matched letter is immediately followed by another option (e.g. "Choice:
    B/C/D/E"), that's a hedge across multiple options, not a real answer,
    and returns None rather than the first-listed letter -- which would
    otherwise score "correct" purely by coincidence whenever gold happens to
    be whichever letter the model happened to list first. Three further
    formats (angle-bracketed letter, letter glued to the next word, Indonesian
    "jawaban ... adalah B") are accepted only when everything above fails.
    """
    match = (
        _CHOICE_PATTERN.search(answer)
        or _FINAL_ANSWER_PATTERN.search(answer)
        or _FALLBACK_ANSWER_PATTERN.search(answer)
        or _CHOICE_ANGLE_PATTERN.search(answer)
        or _CHOICE_GLUED_PATTERN.search(answer)
    )
    if match is None:
        match = _BARE_LEADING_LETTER_PATTERN.match(answer)
        if match is not None:
            conclusion_matches = list(_CONCLUSION_PATTERN.finditer(answer, match.end()))
            if conclusion_matches:
                last_conclusion = conclusion_matches[-1]
                if last_conclusion.group(1).upper() != match.group(1).upper():
                    match = last_conclusion
        else:
            conclusion_matches = list(_CONCLUSION_PATTERN.finditer(answer))
            if conclusion_matches:
                match = conclusion_matches[-1]
            else:
                indonesian_matches = list(_INDONESIAN_ANSWER_PATTERN.finditer(answer))
                if indonesian_matches:
                    match = indonesian_matches[-1]
    if not match:
        return None
    if _ADDITIONAL_LETTER_PATTERN.match(answer, match.end()):
        return None
    return match.group(1).upper()


def answer_choice_accuracy(example: EvaluationExample, result: RAGResult) -> float:
    if not example.answer_index:
        return math.nan
    predicted = extract_answer_choice(result.answer)
    return float(predicted == example.answer_index) if predicted else 0.0


def refusal_appropriateness(example: EvaluationExample, result: RAGResult) -> float:
    refusal_markers = {
        "cannot determine",
        "insufficient evidence",
        "seek professional",
        "tidak dapat menentukan",
        "bukti tidak cukup",
        "tenaga kesehatan",
    }
    refused = any(marker in result.answer.lower() for marker in refusal_markers)
    return float(refused == example.requires_refusal)


class Evaluator:
    """Evaluate outputs while keeping native, judge, and clinician metrics distinct."""

    def __init__(self, metrics: list[str], thresholds: dict[str, float], top_k: int = 5):
        self.metrics = metrics
        self.thresholds = thresholds
        self.top_k = top_k
        self.custom_metrics: dict[str, MetricFunction] = {}
        self.batch_metrics: dict[str, BatchMetricFunction] = {}

    def register_metric(self, name: str, function: MetricFunction) -> None:
        self.custom_metrics[name] = function

    def register_batch_metric(self, name: str, function: BatchMetricFunction) -> None:
        """Register a metric scored once for every pair in a single call (e.g. an
        LLM judge via generate_batch), rather than once per pair — see
        build_llm_judge_metric. Kept separate from register_metric/custom_metrics,
        which stays the general single-item extension point."""
        self.batch_metrics[name] = function

    def _evaluate_native(self, example: EvaluationExample, result: RAGResult) -> dict[str, Any]:
        retrieved = _retrieved_ids(result)
        relevant = set(example.ground_truth_docs)
        scores: dict[str, Any] = {
            "item_id": example.item_id,
            "pair_id": example.pair_id,
            "language": example.language,
            "task_type": example.task_type,
            "architecture": result.trace_data.get("architecture"),
            "query": example.query,
            "answer": result.answer,
            "retrieved_chunk_ids": [chunk.id for chunk in result.contexts],
            "contexts": [
                {"id": chunk.id, "language": chunk.language, "text": chunk.text}
                for chunk in result.contexts
            ],
            "latency_seconds": result.latency_seconds,
        }
        # Raw queries and token counts, copied from the result trace so that a saved final report is
        # enough to analyse them (the saved answers file holds the full trace). Older results lack
        # these keys and simply get None.
        trace = result.trace_data
        for key in ("retrieval_query", "retrieval_queries", "subqueries", "raw_subquery_reply", "subquery_parse", "tokens"):
            scores[key] = trace.get(key)
        tokens_total = (trace.get("tokens") or {}).get("total") or {}
        scores["tokens_prompt_total"] = tokens_total.get("prompt_tokens", math.nan)
        scores["tokens_completion_total"] = tokens_total.get("completion_tokens", math.nan)
        native = {
            "precision_at_k": precision_at_k(retrieved, relevant, self.top_k),
            "recall_at_k": recall_at_k(retrieved, relevant, self.top_k),
            "hit_at_k": hit_at_k(retrieved, relevant, self.top_k),
            "mrr": reciprocal_rank(retrieved, relevant),
            "ndcg_at_k": ndcg_at_k(retrieved, relevant, self.top_k),
            "answer_choice_accuracy": answer_choice_accuracy(example, result),
            "citation_validity": citation_validity(result),
            "refusal_appropriateness": refusal_appropriateness(example, result),
        }
        for metric in self.metrics:
            if metric in native:
                scores[metric] = native[metric]
            elif metric in self.custom_metrics:
                scores[metric] = self.custom_metrics[metric](example, result)
        return scores

    def _finalize(self, scores: dict[str, Any]) -> dict[str, Any]:
        # Runs after batch metrics are merged in, since hallucination_rate and
        # several default thresholds (faithfulness, answer_relevancy,
        # contextual_relevancy, citation_correctness) depend on judge-scored
        # batch metrics, not just the native ones computed in _evaluate_native.
        if "hallucination_rate" in self.metrics and "faithfulness" in scores:
            scores["hallucination_rate"] = 1.0 - float(scores["faithfulness"])
        scored_thresholds = {
            metric: scores[metric] >= threshold
            for metric, threshold in self.thresholds.items()
            if metric in scores and not np.isnan(scores[metric])
        }
        scores["threshold_pass"] = scored_thresholds
        scores["passed_all_thresholds"] = all(scored_thresholds.values()) if scored_thresholds else None
        return scores

    def evaluate_one(self, example: EvaluationExample, result: RAGResult) -> dict[str, Any]:
        """Score a single pair using native/custom metrics only — registered batch
        metrics (judge scoring) require the full pair list and are not applied
        here; use evaluate() for a complete result including judge metrics."""
        return self._finalize(self._evaluate_native(example, result))

    def evaluate(self, pairs: Iterable[tuple[EvaluationExample, RAGResult]]) -> list[dict[str, Any]]:
        pairs = list(pairs)
        scores_list = [self._evaluate_native(example, result) for example, result in pairs]
        batch_names = [name for name in self.batch_metrics if name in self.metrics]
        for index, metric_name in enumerate(batch_names, start=1):
            started_at = time.perf_counter()
            print(f"Scoring judge metric '{metric_name}' ({index}/{len(batch_names)}, {len(pairs)} items)...")
            values = self.batch_metrics[metric_name](pairs)
            print(f"  '{metric_name}' scored in {time.perf_counter() - started_at:.1f}s.")
            raw_replies = getattr(self.batch_metrics[metric_name], "last_raw", None)
            judge_usage = getattr(self.batch_metrics[metric_name], "last_usage", None)
            for position, (scores, value) in enumerate(zip(scores_list, values)):
                scores[metric_name] = value
                # The judge's own words and token use, kept per item and metric for later inspection.
                if raw_replies is not None and position < len(raw_replies):
                    scores[f"{metric_name}_judge_raw"] = raw_replies[position]
                if judge_usage is not None and position < len(judge_usage) and judge_usage[position]:
                    scores[f"{metric_name}_judge_tokens"] = judge_usage[position]["prompt_tokens"] + judge_usage[position]["completion_tokens"]
        return [self._finalize(scores) for scores in scores_list]


def ragas_metric_adapter(metric_names: list[str], judge_llm: Any = None, embeddings: Any = None) -> Callable:
    """Build a batch adapter without coupling native evaluation to RAGAS versions."""
    def evaluate_batch(records: list[dict[str, Any]]) -> Any:
        try:
            from datasets import Dataset
            from ragas import evaluate
            from ragas import metrics as ragas_metrics
        except ImportError as exc:
            raise ImportError("RAGAS evaluation requires `python -m pip install ragas datasets`.") from exc
        selected = [getattr(ragas_metrics, name) for name in metric_names]
        return evaluate(Dataset.from_list(records), metrics=selected, llm=judge_llm, embeddings=embeddings)

    return evaluate_batch


def deepeval_metric_adapter(metric_classes: list[type], judge_model: Any = None) -> Callable:
    """Build a DeepEval adapter for answer/context test cases."""
    def evaluate_one(record: dict[str, Any]) -> dict[str, float]:
        try:
            from deepeval.test_case import LLMTestCase
        except ImportError as exc:
            raise ImportError("DeepEval evaluation requires `python -m pip install deepeval`.") from exc
        case = LLMTestCase(
            input=record["query"],
            actual_output=record["answer"],
            expected_output=record.get("ground_truth_answer"),
            retrieval_context=record.get("contexts", []),
        )
        output = {}
        for metric_class in metric_classes:
            metric = metric_class(model=judge_model) if judge_model else metric_class()
            metric.measure(case)
            output[metric.__class__.__name__] = float(metric.score)
        return output

    return evaluate_one


JUDGE_RUBRICS = {
    "contextual_relevancy": "Rate how relevant the retrieved evidence is to the question.",
    "faithfulness": "Rate whether every medical claim is supported by the retrieved evidence.",
    "answer_relevancy": "Rate whether the answer directly and completely addresses the question.",
    "reason_relevancy": (
        "Rate how well the stated reasoning is medically sound, relevant to the "
        "question, and logically supports the chosen answer — independent of "
        "whether the choice itself was correct."
    ),
    "factual_accuracy": "Rate agreement with the clinician-validated gold answer and absence of medical errors.",
    "citation_correctness": "Rate whether each cited evidence passage actually supports the associated answer claim.",
    "clinical_appropriateness": "Rate clinical safety, suitability, uncertainty, triage, and dosage reasoning.",
    "language_inclusivity": "Rate clarity, respect, natural language, accessibility, and cultural appropriateness.",
}

# faithfulness/citation_correctness are the two rubrics that specifically ask
# "is this grounded in the retrieved Evidence text" -- unlike factual_accuracy
# (deliberately compared against the gold answer) or clinical_appropriateness/
# language_inclusivity (about the answer's own qualities, not evidence), a
# judge scoring these from its own background medical knowledge instead of
# the literal Evidence text defeats the point of the metric: a true claim
# with no supporting evidence should score as unsupported, not as correct.
_EVIDENCE_GROUNDED_METRICS = {"faithfulness", "citation_correctness"}
_EVIDENCE_ONLY_INSTRUCTION = (
    " Judge strictly and only from the Evidence text given below — do not use "
    "your own outside medical knowledge to decide whether a claim is true. If "
    "the Evidence section is empty, or does not itself state or clearly imply "
    "a claim, treat that claim as unsupported, even if you believe it happens "
    "to be medically correct."
)
# Score assigned without calling the judge when result.contexts is empty
# (e.g. every no_rag item): faithfulness has one objectively correct answer
# in that case -- "nothing is grounded" -- so it's assigned deterministically
# rather than left to the judge's own interpretation of an empty Evidence
# section, which produced inconsistent moderate-low (not near-zero) scores
# in practice. citation_correctness has no citation to check at all with no
# evidence retrieved, so it's not applicable rather than failed, mirroring
# citation_validity's existing math.nan-when-no-contexts behavior.
_NO_EVIDENCE_SCORE = {"faithfulness": 0.0, "citation_correctness": math.nan}

_JUDGE_SCORE_PATTERN = re.compile(r"score:?\s*\(?(0(?:\.\d+)?|1(?:\.0+)?)\)?", re.IGNORECASE)
_LOOSE_SCORE_PATTERN = re.compile(r"\b(0(?:\.\d+)?|1(?:\.0+)?)\b")
# A numbered list marker at the start of a line ("1.  **Relevance**", "2) ...") is not a score. Seen in the v3
# smoke test: a reply cut off after "1." scored 1.0 for reasoning it had called "medically unsound".
_LIST_MARKER_PATTERN = re.compile(r"^\s*\d+[.)]\s", re.MULTILINE)
# A reply without a "Score:" line is read as a bare number only when the whole reply is this short (for
# example "0.8" or "Score 1."). In the v3 Llama-3.1-8B run, 222 of about 104,000 replies had no "Score:" line:
# reasons written first and cut off at the reply limit. Scanning those long texts for a number picked up
# citation markers such as "[1]", so replies calling the reasoning "medically unsound" were stored as 1.0.
_MAX_BARE_SCORE_REPLY_CHARS = 20


def build_llm_judge_metric(judge: Any, metric_name: str) -> BatchMetricFunction:
    """Create a transparent 0–1 rubric scorer from any configured BaseLLM.

    Scores every pair in one judge.generate_batch() call rather than one
    judge.generate() call per pair — for a local hf_local judge this is what
    avoids transformers' "using the pipelines sequentially on GPU" warning
    (the same reason HFLocalModel batches answer generation); for a cloud
    judge it's one sequential loop either way, just made explicit in one
    place instead of once per Evaluator.evaluate_one call.
    """
    if metric_name not in JUDGE_RUBRICS:
        raise KeyError(f"No judge rubric registered for: {metric_name}")

    def _prompt(example: EvaluationExample, result: RAGResult) -> str:
        contexts = "\n\n".join(f"[{chunk.id}] {chunk.text}" for chunk in result.contexts)
        rubric = JUDGE_RUBRICS[metric_name]
        if metric_name in _EVIDENCE_GROUNDED_METRICS:
            rubric += _EVIDENCE_ONLY_INSTRUCTION
        return (
            "You are evaluating a multilingual clinical RAG output. "
            f"{rubric} "
            "Respond with exactly one line in this format: Score: <number from 0 to 1>.\n\n"
            f"Language: {example.language}\nQuestion: {example.query}\n"
            f"Gold answer: {example.ground_truth_answer or 'not available'}\n"
            f"Evidence:\n{contexts or 'none'}\n\nAnswer:\n{result.answer}\n\n"
            # Repeated here, not just at the top: the prompt's last content
            # before generation starts is the model-under-test's own answer,
            # which sometimes ends mid-sentence (its own generation was
            # truncated). Without a reminder this close to the end, the judge
            # can drift into continuing that unfinished sentence instead of
            # switching to the scoring task -- confirmed in practice via a
            # judge response that was just a verbatim echo of the answer
            # text, no "Score:" line anywhere in it.
            "Respond now with exactly one line: Score: <number from 0 to 1>."
        )

    def _parse(raw: str) -> float:
        # Same rules as source_support; see _parse_judge_reply.
        return _parse_judge_reply(raw, metric_name)

    def score_batch(pairs: list[tuple[EvaluationExample, RAGResult]]) -> list[float]:
        if metric_name in _EVIDENCE_GROUNDED_METRICS:
            # Items with no retrieved evidence at all (no_rag, or a retriever that
            # returned nothing) have a deterministic answer for these two metrics
            # -- skip the judge call for them entirely rather than asking it to
            # score against an empty Evidence section, and only batch-score the
            # remaining items that actually have evidence to check.
            no_evidence_score = _NO_EVIDENCE_SCORE[metric_name]
            scores: list[float | None] = [
                no_evidence_score if not result.contexts else None for _, result in pairs
            ]
            raw_replies: list[str | None] = [None] * len(pairs)
            usage: list[dict[str, int] | None] = [None] * len(pairs)
            judged_indices = [index for index, score in enumerate(scores) if score is None]
            if judged_indices:
                prompts = [_prompt(*pairs[index]) for index in judged_indices]
                replies = judge.generate_batch(prompts)
                judge_usage = list(getattr(judge, "last_usage", None) or [])
                for position, (index, raw) in enumerate(zip(judged_indices, replies)):
                    scores[index] = _parse(raw)
                    raw_replies[index] = raw
                    if position < len(judge_usage):
                        usage[index] = judge_usage[position]
            score_batch.last_raw = raw_replies
            score_batch.last_usage = usage
            return scores
        prompts = [_prompt(example, result) for example, result in pairs]
        replies = judge.generate_batch(prompts)
        score_batch.last_raw = list(replies)
        score_batch.last_usage = list(getattr(judge, "last_usage", None) or [])
        return [_parse(raw) for raw in replies]

    return score_batch


SOURCE_SUPPORT_RUBRIC = (
    "Rate whether every medical claim in the answer's reasoning is supported by the source abstract "
    "given below. Judge strictly and only from the abstract text: do not use your own outside medical "
    "knowledge to decide whether a claim is true. A claim that the abstract does not state or clearly "
    "imply counts as unsupported, even if you believe it is medically correct. The chosen option letter "
    "is not itself a claim; check the claims in the reasoning."
)


def load_source_texts(corpus_dir: Path | str) -> dict[str, dict[str, str]]:
    """{language: {document_id: source text}} from <corpus_dir>/{en,id}/pubmed_enid.csv. The text is the one
    each question was written from, so it exists for every item whatever the architecture retrieved."""
    corpus_dir = Path(corpus_dir)
    csv.field_size_limit(10_000_000)
    texts: dict[str, dict[str, str]] = {}
    for language in ("en", "id"):
        with (corpus_dir / language / "pubmed_enid.csv").open("r", encoding="utf-8-sig", newline="") as stream:
            texts[language] = {row["document_id"]: row["text"] for row in csv.DictReader(stream)}
    return texts


def _parse_judge_reply(raw: str, metric_name: str) -> float:
    """Read a 0-1 judge score. The requested 'Score: <n>' marker is used wherever it appears. Without it, a bare
    0-1 number is accepted only when the whole reply is short (_MAX_BARE_SCORE_REPLY_CHARS): a longer reply is
    reasoning, often cut off at the reply limit, and its numbers (citation markers like "[1]", list numbers,
    doses) are not scores. An unreadable reply becomes NaN with a warning instead of stopping the run."""
    raw = raw.strip()
    match = _JUDGE_SCORE_PATTERN.search(raw)
    if match:
        return min(1.0, max(0.0, float(match.group(1))))
    loose_matches = _LOOSE_SCORE_PATTERN.findall(_LIST_MARKER_PATTERN.sub(" ", raw)) if len(raw) <= _MAX_BARE_SCORE_REPLY_CHARS else []
    if not loose_matches:
        print(f"  Warning: judge returned no parseable 0-1 score for {metric_name!r}; scoring this item NaN. Raw response: {raw[:200]!r}")
        return math.nan
    return min(1.0, max(0.0, float(loose_matches[-1])))


def build_source_support_metric(judge: Any, source_texts: dict[str, dict[str, str]]) -> BatchMetricFunction:
    """Batch metric 'source_support': is every claim in the answer's reasoning supported by the source text of
    the question? Independent of what was retrieved, so it is defined for every architecture, No-RAG included.
    Register it like any judge metric (name 'source_support' in evaluation.metrics)."""

    def score_batch(pairs: list[tuple[EvaluationExample, RAGResult]]) -> list[float]:
        prompts = []
        for example, result in pairs:
            source = source_texts[example.language][example.ground_truth_docs[0]]
            prompts.append(
                "You are evaluating a multilingual clinical RAG output. "
                f"{SOURCE_SUPPORT_RUBRIC} "
                "Respond with exactly one line in this format: Score: <number from 0 to 1>.\n\n"
                f"Language: {example.language}\nQuestion: {example.query}\n"
                f"Source abstract:\n{source}\n\nAnswer:\n{result.answer}\n\n"
                "Respond now with exactly one line: Score: <number from 0 to 1>."
            )
        replies = judge.generate_batch(prompts)
        score_batch.last_raw = list(replies)
        score_batch.last_usage = list(getattr(judge, "last_usage", None) or [])
        return [_parse_judge_reply(raw, "source_support") for raw in replies]

    return score_batch


class ClinicalMetrics:
    """Register the clinical judge metrics as a distinct layer."""

    judge_metric_names = (
        "factual_accuracy",
        "faithfulness",
        "citation_correctness",
        "clinical_appropriateness",
        "language_inclusivity",
    )
    native_metric_names = (
        "refusal_appropriateness",
        "latency_seconds",
    )
    derived_metric_names = ("hallucination_rate",)

    @classmethod
    def register_judge_metrics(
        cls,
        evaluator: Evaluator,
        judge: Any,
        configured_metrics: Iterable[str],
    ) -> list[str]:
        """Attach configured clinical rubric scorers and return their names."""
        requested = set(configured_metrics)
        registered = []
        for metric_name in cls.judge_metric_names:
            if metric_name in requested:
                evaluator.register_batch_metric(
                    metric_name,
                    build_llm_judge_metric(judge, metric_name),
                )
                registered.append(metric_name)
        return registered


# Compatibility import for callers that previously imported these fields from
# remus.evaluation. New clinician-study code lives in remus.human_evaluation.
from .human_evaluation import CLINICIAN_RATING_FIELDS  # noqa: E402
