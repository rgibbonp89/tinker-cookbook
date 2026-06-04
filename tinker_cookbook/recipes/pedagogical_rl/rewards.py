"""
G_spike computation for the teacher's pedagogy reward.

G_spike measures how "learnable" a teacher trajectory is for the current
student — it penalises trajectories that contain tokens the student finds
catastrophically surprising, using a log-sum-exp spike detector.
"""

import logging

import numpy as np

logger = logging.getLogger(__name__)

# Type alias: per-position top-K data for one trajectory.
# topk_at_pos[t] is either None (first token position) or a list of
# (token_id, log_prob) pairs, ordered by descending log_prob.
TopKAtPos = list[tuple[int, float]] | None
TopKForTrajectory = list[TopKAtPos]


def compute_g_spike(
    teacher_tokens: list[list[int]],
    student_topk_logprobs: list[TopKForTrajectory],
    prompt_length: int,
    beta: float = 5.0,
    lam: float = 1.0,
    topk_floor: float = 8.0,
) -> tuple[np.ndarray, float]:
    """Compute spike-aware learnability scores for a batch of teacher trajectories.

    Args:
        teacher_tokens: Sampled token IDs for each trajectory (completion only).
        student_topk_logprobs: From student_sampler.sample_async with
            include_prompt_logprobs=True, topk_prompt_logprobs=K.
            Indexed as [traj_idx][position_in_full_seq], where full_seq =
            student_prompt + teacher_completion.  We extract completion
            positions using prompt_length.
        prompt_length: Number of tokens in the student prompt (used to index
            into student_topk_logprobs for completion positions).
        beta: Spike sensitivity. Higher → penalise max-gap more; 0 → mean gap.
        lam: Overall learnability weight in the penalty exponent.
        topk_floor: Fallback d_t (log-prob units) when the teacher's token
            falls outside the student's top-K.  ~8 ≈ probability ratio 3000×.

    Returns:
        (g_spike_scores, frac_outside_topk) where g_spike_scores[i] ∈ (0, 1]
        and frac_outside_topk is the fraction of positions where the teacher
        token was absent from the student's top-K (health-check metric).
    """
    g_spike_scores = []
    total_positions = 0
    outside_topk_count = 0

    for tokens, topk_full_seq in zip(teacher_tokens, student_topk_logprobs):
        d_values = []
        for t, token_id in enumerate(tokens):
            pos = prompt_length + t
            if pos >= len(topk_full_seq) or topk_full_seq[pos] is None:
                # Should not happen for valid completion positions — use floor
                d_values.append(topk_floor)
                outside_topk_count += 1
                total_positions += 1
                continue

            topk_at_pos = topk_full_seq[pos]
            assert topk_at_pos is not None

            # Build lookup dict: token_id -> log_prob
            topk_dict = {tok: lp for tok, lp in topk_at_pos}
            log_p_max = max(topk_dict.values())

            if token_id in topk_dict:
                log_p_teacher_token = topk_dict[token_id]
            else:
                log_p_teacher_token = log_p_max - topk_floor
                outside_topk_count += 1

            d_t = log_p_max - log_p_teacher_token
            d_values.append(d_t)
            total_positions += 1

        if not d_values:
            g_spike_scores.append(1.0)
            continue

        d_array = np.array(d_values, dtype=np.float64)
        # LogSumExp spike penalty: (λ/β) * log(mean(exp(β * d_t)))
        spike_penalty = (lam / beta) * float(np.log(np.mean(np.exp(beta * d_array))))
        g_spike_scores.append(float(np.exp(-spike_penalty)))

    frac_outside = outside_topk_count / max(total_positions, 1)
    return np.array(g_spike_scores, dtype=np.float64), frac_outside
