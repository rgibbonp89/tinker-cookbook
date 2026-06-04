"""
Dataset loading and prompt construction for pedagogical RL.

Provides (problem, answer) pairs from GSM8K or Hendrycks MATH, and builds
separate teacher prompts (with privileged answer hint) and student prompts
(without).
"""

import math
from dataclasses import dataclass
from typing import Literal, cast

import tinker
from datasets import Dataset, load_dataset

from tinker_cookbook import renderers
from tinker_cookbook.recipes.math_rl.math_env import (
    MathEnv,
    extract_gsm8k_final_answer,
    safe_grade,
)
from tinker_cookbook.recipes.math_rl.math_grading import extract_boxed


@dataclass
class PedagogicalMathRow:
    problem: str
    answer: str  # ground-truth answer used for verification and teacher hinting


_QUESTION_SUFFIX = " Write your answer in \\boxed{} format."

_FEWSHOT_PREFIX: list[renderers.Message] = MathEnv.standard_fewshot_prefix()


class PedagogicalMathDataset:
    """Iterates a math dataset as batches of (problem, answer) rows."""

    def __init__(
        self,
        ds: Dataset,
        batch_size: int,
    ) -> None:
        self.ds = ds
        self.batch_size = batch_size

    def get_batch(self, index: int) -> list[PedagogicalMathRow]:
        start = index * self.batch_size
        end = min((index + 1) * self.batch_size, len(self.ds))
        assert start < end, "batch index out of range"
        return [self._to_row(row) for row in self.ds.select(range(start, end))]  # type: ignore[arg-type]

    def _to_row(self, row: dict) -> PedagogicalMathRow:
        raise NotImplementedError

    def __len__(self) -> int:
        return math.ceil(len(self.ds) / self.batch_size)


class GSM8KDataset(PedagogicalMathDataset):
    def _to_row(self, row: dict) -> PedagogicalMathRow:
        answer = extract_gsm8k_final_answer(row["answer"])
        return PedagogicalMathRow(problem=row["question"], answer=answer)


class HendrycksMathDataset(PedagogicalMathDataset):
    def _to_row(self, row: dict) -> PedagogicalMathRow:
        try:
            answer = extract_boxed(row["solution"])
        except ValueError:
            answer = ""
        return PedagogicalMathRow(problem=row["problem"], answer=answer)


def load_dataset_split(
    dataset_name: Literal["gsm8k", "math"],
    batch_size: int,
    split: Literal["train", "test"],
    seed: int = 0,
) -> PedagogicalMathDataset:
    if dataset_name == "gsm8k":
        ds = cast(Dataset, load_dataset("openai/gsm8k", "main", split=split))
        if split == "train":
            ds = ds.shuffle(seed=seed)
        return GSM8KDataset(ds, batch_size)
    elif dataset_name == "math":
        if split == "train":
            from tinker_cookbook.recipes.math_rl.math_env import _get_hendrycks_math_train

            ds = _get_hendrycks_math_train().shuffle(seed=seed)
        else:
            from tinker_cookbook.recipes.math_rl.math_env import _get_hendrycks_math_test

            ds = _get_hendrycks_math_test()
        return HendrycksMathDataset(ds, batch_size)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name!r}. Choose 'gsm8k' or 'math'.")


def build_teacher_prompt(
    row: PedagogicalMathRow,
    renderer: renderers.Renderer,
) -> tinker.ModelInput:
    """Prompt that includes the privileged answer hint (teacher only)."""
    question = (
        row.problem
        + _QUESTION_SUFFIX
        + f"\n\n[Hint: The answer is {row.answer}. Show the full derivation.]"
    )
    convo: list[renderers.Message] = [
        *_FEWSHOT_PREFIX,
        {"role": "user", "content": question},
    ]
    return renderer.build_generation_prompt(convo)


def build_student_prompt(
    row: PedagogicalMathRow,
    renderer: renderers.Renderer,
) -> tinker.ModelInput:
    """Prompt without privileged context (student and Phase B teacher sampling)."""
    convo: list[renderers.Message] = [
        *_FEWSHOT_PREFIX,
        {"role": "user", "content": row.problem + _QUESTION_SUFFIX},
    ]
    return renderer.build_generation_prompt(convo)


def verify_answer(row: PedagogicalMathRow, response_str: str, dataset_name: str) -> float:
    """Return 1.0 if the response contains the correct answer, else 0.0."""
    try:
        given = extract_boxed(response_str)
    except ValueError:
        return 0.0
    if dataset_name == "gsm8k":
        try:
            return 1.0 if int(given.replace(",", "")) == int(row.answer.replace(",", "")) else 0.0
        except (ValueError, AttributeError):
            return 0.0
    else:
        return 1.0 if safe_grade(given, row.answer) else 0.0
