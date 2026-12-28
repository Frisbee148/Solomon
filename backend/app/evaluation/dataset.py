import json
import re
from collections.abc import Iterable
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

_VERSION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_QUESTION_NON_ALNUM_PATTERN = re.compile(r"[^a-z0-9]+")


class MalformedEvalSampleError(ValueError):
    pass


class EvalCategory(StrEnum):
    SINGLE_PAPER_FACTUAL = "single_paper_factual"
    METHODOLOGY_EXTRACTION = "methodology_extraction"
    ARCHITECTURE_COMPARISON = "architecture_comparison"
    DATASET_COMPARISON = "dataset_comparison"
    RESULT_COMPARISON = "result_comparison"
    MULTI_PAPER_REASONING = "multi_paper_reasoning"
    MULTI_HOP = "multi_hop"
    TABLE_EQUATION = "table_equation"
    RESEARCH_LIMITATION = "research_limitation"
    UNANSWERABLE = "unanswerable"
    AMBIGUOUS = "ambiguous"


class LabelStatus(StrEnum):
    CURATED_VERIFIED = "curated_verified"
    UNVERIFIED_GENERATED = "unverified_generated"
    HUMAN_VERIFIED = "human_verified"


NON_GROUNDED_CATEGORIES: frozenset[EvalCategory] = frozenset(
    {EvalCategory.UNANSWERABLE, EvalCategory.AMBIGUOUS}
)
VALID_SPLITS: tuple[str, str] = ("dev", "test")


def normalize_question(question: str) -> str:
    return _QUESTION_NON_ALNUM_PATTERN.sub(" ", question.lower()).strip()


class EvalSample(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    sample_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    expected_answer: str = Field(min_length=1)
    relevant_paper_ids: list[str]
    relevant_passage_ids: list[str]
    relevant_pages: list[int]
    category: EvalCategory
    split: Literal["dev", "test"]
    label_status: LabelStatus
    dataset_version: str = Field(min_length=1)

    @field_validator("relevant_paper_ids", "relevant_passage_ids")
    @classmethod
    def validate_id_list(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        for item in values:
            stripped = item.strip()
            if not stripped:
                raise ValueError("Identifier lists must not contain blank entries")
            cleaned.append(stripped)
        return cleaned

    @field_validator("relevant_pages", mode="before")
    @classmethod
    def validate_pages_not_bool(cls, values: Any) -> Any:
        if isinstance(values, list):
            for page in values:
                if isinstance(page, bool):
                    raise ValueError("relevant_pages entries must be integers, not booleans")
        return values

    @field_validator("relevant_pages")
    @classmethod
    def validate_pages(cls, values: list[int]) -> list[int]:
        for page in values:
            if page < 1:
                raise ValueError("relevant_pages entries must be >= 1")
        return values

    @model_validator(mode="after")
    def validate_grounding_requirements(self) -> "EvalSample":
        if self.category not in NON_GROUNDED_CATEGORIES:
            if not self.relevant_paper_ids:
                raise ValueError(
                    "relevant_paper_ids must be non-empty for grounded categories"
                )
            if not self.relevant_passage_ids:
                raise ValueError(
                    "relevant_passage_ids must be non-empty for grounded categories"
                )
        return self


def _validate_split(split: str) -> Literal["dev", "test"]:
    if split not in VALID_SPLITS:
        raise MalformedEvalSampleError(f"Invalid split {split!r}; expected 'dev' or 'test'")
    return split


def _count_categories(samples: list[EvalSample]) -> dict[str, int]:
    counts = {category.value: 0 for category in EvalCategory}
    for sample in samples:
        counts[sample.category.value] += 1
    return counts


def _count_label_statuses(samples: list[EvalSample]) -> dict[str, int]:
    counts = {status.value: 0 for status in LabelStatus}
    for sample in samples:
        counts[sample.label_status.value] += 1
    return counts


def _validate_split_integrity(
    samples: list[EvalSample],
    version: str,
    split: str,
) -> None:
    seen_ids: set[str] = set()
    for sample in samples:
        if sample.dataset_version != version:
            raise MalformedEvalSampleError(
                f"Sample {sample.sample_id!r} has dataset_version={sample.dataset_version!r}, "
                f"expected {version!r}"
            )
        if sample.split != split:
            raise MalformedEvalSampleError(
                f"Sample {sample.sample_id!r} has split={sample.split!r}, expected {split!r}"
            )
        if sample.sample_id in seen_ids:
            raise MalformedEvalSampleError(
                f"Duplicate sample_id {sample.sample_id!r} in split {split!r}"
            )
        seen_ids.add(sample.sample_id)


def _validate_disjoint_splits(
    dev_samples: list[EvalSample],
    test_samples: list[EvalSample],
) -> None:
    dev_ids = {sample.sample_id for sample in dev_samples}
    test_ids = {sample.sample_id for sample in test_samples}
    overlapping_ids = sorted(dev_ids & test_ids)
    if overlapping_ids:
        raise MalformedEvalSampleError(
            f"Overlapping sample_id values between dev and test splits: {overlapping_ids[:5]}"
        )

    dev_questions = {normalize_question(sample.question) for sample in dev_samples}
    test_questions = {normalize_question(sample.question) for sample in test_samples}
    overlapping_questions = sorted(dev_questions & test_questions)
    if overlapping_questions:
        raise MalformedEvalSampleError(
            "Overlapping normalized questions between dev and test splits: "
            f"{overlapping_questions[:3]}"
        )


class EvalDatasetLoader:
    def __init__(self, base_dir: Path | str = Path("data/eval")) -> None:
        self.base_dir = Path(base_dir)

    def _version_dir(self, version: str) -> Path:
        if not version or not _VERSION_PATTERN.fullmatch(version):
            raise MalformedEvalSampleError(f"Invalid dataset version identifier: {version!r}")
        return self.base_dir / version

    def load(self, version: str, split: str) -> list[EvalSample]:
        validated_split = _validate_split(split)
        split_path = self._version_dir(version) / f"{validated_split}.jsonl"
        if not split_path.is_file():
            raise FileNotFoundError(f"Evaluation dataset split not found: {split_path}")

        raw_lines = split_path.read_text(encoding="utf-8").splitlines()
        samples: list[EvalSample] = []
        for line_no, raw_line in enumerate(raw_lines, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise MalformedEvalSampleError(
                    f"Malformed JSON in {split_path} line {line_no}: {exc}"
                ) from exc
            if not isinstance(payload, dict):
                raise MalformedEvalSampleError(
                    f"Expected JSON object in {split_path} line {line_no}"
                )
            try:
                sample = EvalSample.model_validate(payload)
            except ValidationError as exc:
                raise MalformedEvalSampleError(
                    f"Invalid EvalSample schema in {split_path} line {line_no}: {exc}"
                ) from exc
            samples.append(sample)

        if not samples:
            raise MalformedEvalSampleError(f"Evaluation dataset split is empty: {split_path}")

        _validate_split_integrity(samples, version, validated_split)
        return samples

    def load_all(self, version: str) -> tuple[list[EvalSample], list[EvalSample]]:
        dev_samples = self.load(version, "dev")
        test_samples = self.load(version, "test")
        _validate_disjoint_splits(dev_samples, test_samples)
        return dev_samples, test_samples

    def save_dataset(
        self,
        version: str,
        dev_samples: list[EvalSample],
        test_samples: list[EvalSample],
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        version_dir = self._version_dir(version)
        _validate_split_integrity(dev_samples, version, "dev")
        _validate_split_integrity(test_samples, version, "test")
        _validate_disjoint_splits(dev_samples, test_samples)

        version_dir.mkdir(parents=True, exist_ok=True)
        for split_name, samples in (("dev", dev_samples), ("test", test_samples)):
            split_path = version_dir / f"{split_name}.jsonl"
            content = "".join(f"{sample.model_dump_json()}\n" for sample in samples)
            split_path.write_text(content, encoding="utf-8")

        all_samples = dev_samples + test_samples
        manifest = {
            "dataset_version": version,
            "total_samples": len(all_samples),
            "split_counts": {
                "dev": len(dev_samples),
                "test": len(test_samples),
            },
            "category_counts": _count_categories(all_samples),
            "category_counts_by_split": {
                "dev": _count_categories(dev_samples),
                "test": _count_categories(test_samples),
            },
            "label_status_counts": _count_label_statuses(all_samples),
            "label_status_counts_by_split": {
                "dev": _count_label_statuses(dev_samples),
                "test": _count_label_statuses(test_samples),
            },
            "metadata": dict(metadata or {}),
        }
        manifest_path = version_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return version_dir

    def promote_samples(
        self,
        version: str,
        sample_ids: Iterable[str],
        new_status: LabelStatus = LabelStatus.HUMAN_VERIFIED,
    ) -> int:
        targets = list(dict.fromkeys(item.strip() for item in sample_ids if item.strip()))
        if not targets:
            return 0

        target_set = set(targets)
        dev_samples, test_samples = self.load_all(version)
        found_ids: set[str] = set()
        promoted_count = 0

        def _update_split(samples: list[EvalSample]) -> list[EvalSample]:
            nonlocal promoted_count
            updated: list[EvalSample] = []
            for sample in samples:
                if sample.sample_id in target_set:
                    found_ids.add(sample.sample_id)
                    if sample.label_status != new_status:
                        sample = sample.model_copy(update={"label_status": new_status})
                        promoted_count += 1
                updated.append(sample)
            return updated

        updated_dev = _update_split(dev_samples)
        updated_test = _update_split(test_samples)
        missing_ids = sorted(target_set - found_ids)
        if missing_ids:
            raise MalformedEvalSampleError(
                f"Cannot promote unknown sample_id values: {missing_ids}"
            )

        metadata: dict[str, Any] = {}
        manifest_path = self._version_dir(version) / "manifest.json"
        if manifest_path.is_file():
            existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(existing_manifest, dict) and isinstance(
                existing_manifest.get("metadata"), dict
            ):
                metadata = existing_manifest["metadata"]

        self.save_dataset(version, updated_dev, updated_test, metadata=metadata)
        return promoted_count
