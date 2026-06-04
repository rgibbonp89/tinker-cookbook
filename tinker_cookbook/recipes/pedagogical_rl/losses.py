"""
Surprisal-gated imitation loss for student assimilation (Phase B).

Gate weights are computed CPU-side from the student's top-K logprobs,
then embedded into cross_entropy datums.  This avoids needing a custom
server-side loss function.

Gate: w_t = σ(κ × (log π_S(τ_t | context) − γ))
  w_t ≈ 1  when student already assigns reasonable probability to the teacher token
  w_t ≈ 0  when the token is highly surprising (student not ready to absorb it)
"""

import math

import tinker
import torch
from tinker import TensorData

from tinker_cookbook.recipes.pedagogical_rl.rewards import TopKForTrajectory


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def compute_gate_weights(
    student_topk_logprobs: TopKForTrajectory,
    teacher_completion_tokens: list[int],
    prompt_length: int,
    kappa: float = 2.0,
    gamma: float = -3.0,
    topk_floor: float = 8.0,
) -> list[float]:
    """Compute per-token sigmoid gate weights for one trajectory.

    Args:
        student_topk_logprobs: Full-sequence top-K logprobs from student sampler.
            Indexed by position in (student_prompt + teacher_completion).
        teacher_completion_tokens: Token IDs of the teacher's completion.
        prompt_length: Number of tokens in the student prompt.
        kappa: Gate steepness. Higher → sharper threshold.
        gamma: Gate threshold in log-prob units. Tokens with log π_S > γ pass.
        topk_floor: Fallback d_t when the teacher token is outside top-K.

    Returns:
        List of gate weights, one per completion token.
    """
    gates = []
    for t, token_id in enumerate(teacher_completion_tokens):
        pos = prompt_length + t
        if pos >= len(student_topk_logprobs) or student_topk_logprobs[pos] is None:
            log_p_student = -topk_floor
        else:
            topk_at_pos = student_topk_logprobs[pos]
            assert topk_at_pos is not None
            topk_dict = {tok: lp for tok, lp in topk_at_pos}
            log_p_max = max(topk_dict.values())
            if token_id in topk_dict:
                log_p_student = topk_dict[token_id]
            else:
                log_p_student = log_p_max - topk_floor
        gates.append(_sigmoid(kappa * (log_p_student - gamma)))
    return gates


def build_assimilation_datum(
    student_prompt: tinker.ModelInput,
    student_prompt_tokens: list[int],
    teacher_completion_tokens: list[int],
    gate_weights: list[float],
) -> tinker.Datum:
    """Build a cross_entropy datum for student assimilation of one teacher trajectory.

    Args:
        student_prompt: ModelInput for the student's prompt.
        student_prompt_tokens: Flat token list for the student prompt (length P).
        teacher_completion_tokens: Token IDs of the teacher's completion (length C).
        gate_weights: Per-completion-token gate values (length C).

    Returns:
        Datum with cross_entropy loss_fn_inputs: target_tokens and weights.
        Prompt positions have weight 0; completion positions have their gate weight.
    """
    C = len(teacher_completion_tokens)
    assert len(gate_weights) == C, "gate_weights length must match completion length"

    # model_input: student_prompt tokens + teacher_completion[:-1]  (length P + C - 1)
    if C > 1:
        model_input = tinker.ModelInput(
            chunks=[
                *student_prompt.chunks,
                tinker.EncodedTextChunk(tokens=teacher_completion_tokens[:-1]),
            ]
        )
    else:
        model_input = student_prompt

    P = len(student_prompt_tokens)

    # target_tokens: student_prompt[1:] + teacher_completion  (length P + C - 1)
    target_tokens = student_prompt_tokens[1:] + list(teacher_completion_tokens)

    # weights: zeros for prompt positions, gate values for completion positions
    # Position i in model_input predicts target_tokens[i].
    # Position P-1 predicts teacher_completion[0], position P-1+t predicts completion[t].
    weights = [0.0] * (P - 1) + list(gate_weights)

    assert model_input.length == len(target_tokens) == len(weights), (
        f"length mismatch: model_input={model_input.length}, "
        f"target_tokens={len(target_tokens)}, weights={len(weights)}"
    )

    return tinker.Datum(
        model_input=model_input,
        loss_fn_inputs={
            "target_tokens": TensorData.from_torch(torch.tensor(target_tokens, dtype=torch.long)),
            "weights": TensorData.from_torch(torch.tensor(weights, dtype=torch.float32)),
        },
    )
