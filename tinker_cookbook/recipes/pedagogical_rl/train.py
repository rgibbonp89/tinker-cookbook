"""
Pedagogical RL — outer training loop.

Two phases alternate per outer step:

  Phase A: Train the teacher with GRPO + pedagogy reward (student frozen).
           Reward = R(answer correctness) × G_spike(learnability for student).

  Phase B: Train the student with surprisal-gated imitation loss (teacher frozen).
           Loss weights down-weight tokens the student isn't ready to absorb.

Reference: https://noahziems.com/pedagogical-rl
"""

from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path
from typing import Literal

import chz
import tinker
import torch
from tinker import TensorData

from tinker_cookbook import checkpoint_utils, cli_utils, model_info
from tinker_cookbook import renderers as renderers_mod
from tinker_cookbook.recipes.pedagogical_rl.env import (
    PedagogicalMathDataset,
    build_student_prompt,
    build_teacher_prompt,
    load_dataset_split,
)
from tinker_cookbook.recipes.pedagogical_rl.losses import (
    build_assimilation_datum,
    compute_gate_weights,
)
from tinker_cookbook.recipes.pedagogical_rl.rewards import TopKForTrajectory, compute_g_spike
from tinker_cookbook.recipes.math_rl.math_env import Gsm8kDatasetBuilder, MathDatasetBuilder
from tinker_cookbook.rl.metric_util import RLTestSetEvaluator
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tinker_cookbook.utils import ml_log
from tinker_cookbook.utils.git_rev import recipe_user_metadata

logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)


@chz.chz
class Config:
    model_name: str = "meta-llama/Llama-3.1-8B-Instruct"
    lora_rank: int = 32
    learning_rate: float = 4e-5
    log_path: str = "/tmp/tinker-examples/pedagogical-rl"
    wandb_project: str | None = None
    wandb_name: str | None = None
    base_url: str | None = None

    # Dataset
    dataset_name: Literal["gsm8k", "math"] = "gsm8k"
    batch_size: int = 32   # problems per batch
    seed: int = 0

    # Outer loop
    num_outer_steps: int = 20
    num_teacher_steps: int = 10   # Phase A batches per outer step
    num_assimilation_steps: int = 10  # Phase B batches per outer step

    # Sampling
    group_size: int = 8    # teacher rollouts per problem (for GRPO advantage)
    max_tokens: int = 512
    temperature: float = 1.0
    topk_k: int = 64       # K for top-K logprob queries (G_spike and gate weights)

    # G_spike hyperparameters
    beta: float = 5.0      # spike sensitivity (∞ → max gap, 0 → avg gap)
    lam: float = 1.0       # learnability weight in penalty exponent
    topk_floor: float = 8.0  # fallback d_t for out-of-top-K tokens

    # Surprisal gate hyperparameters
    kappa: float = 2.0     # gate steepness
    gamma: float = -3.0    # gate threshold in log-prob units

    # Eval / checkpointing
    eval_every: int = 5    # outer steps between evals
    save_every: int = 5    # outer steps between checkpoints
    ttl_seconds: int | None = 604800   # 7 days


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _model_input_to_tokens(model_input: tinker.ModelInput) -> list[int]:
    tokens: list[int] = []
    for chunk in model_input.chunks:
        if isinstance(chunk, tinker.EncodedTextChunk):
            tokens.extend(chunk.tokens)
    return tokens


def _make_adam_params(lr: float) -> tinker.AdamParams:
    return tinker.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8)


# ---------------------------------------------------------------------------
# Phase A: teacher training
# ---------------------------------------------------------------------------


async def train_teacher_phase(
    teacher_client: tinker.TrainingClient,
    student_sampler: tinker.SamplingClient,
    train_dataset: PedagogicalMathDataset,
    renderer: renderers_mod.Renderer,
    config: Config,
    ml_logger: ml_log.Logger,
    global_step: int,
) -> int:
    """Run config.num_teacher_steps GRPO updates on the teacher.

    The student is frozen; student_sampler is pinned to its current weights.
    Returns updated global_step.
    """
    sampling_params = tinker.SamplingParams(
        max_tokens=config.max_tokens,
        temperature=config.temperature,
        stop=renderer.get_stop_sequences(),
    )
    adam_params = _make_adam_params(config.learning_rate)

    for step_idx in range(config.num_teacher_steps):
        batch = train_dataset.get_batch(step_idx % len(train_dataset))
        if not batch:
            continue

        teacher_sampler = await teacher_client.save_weights_and_get_sampling_client_async()

        # Build teacher and student prompts
        teacher_prompts = [build_teacher_prompt(row, renderer) for row in batch]
        student_prompts = [build_student_prompt(row, renderer) for row in batch]
        student_prompt_tokens = [_model_input_to_tokens(p) for p in student_prompts]

        # Sample group_size teacher trajectories per problem (all in parallel)
        teacher_responses = await asyncio.gather(*[
            teacher_sampler.sample_async(
                prompt=tp,
                num_samples=config.group_size,
                sampling_params=sampling_params,
            )
            for tp in teacher_prompts
        ])

        # Build full sequences for student top-K evaluation:
        # student_prompt + teacher_completion for each of P*G trajectories
        eval_seqs: list[tinker.ModelInput] = []
        eval_meta: list[tuple[int, int]] = []  # (problem_idx, seq_idx)
        for p_idx, (response, sp) in enumerate(zip(teacher_responses, student_prompts)):
            for g_idx, seq in enumerate(response.sequences):
                eval_seqs.append(
                    tinker.ModelInput(chunks=[
                        *sp.chunks,
                        tinker.EncodedTextChunk(tokens=list(seq.tokens)),
                    ])
                )
                eval_meta.append((p_idx, g_idx))

        # Query student's top-K logprobs for all teacher completions (parallel)
        student_topk_responses = await asyncio.gather(*[
            student_sampler.sample_async(
                prompt=seq,
                num_samples=1,
                sampling_params=tinker.SamplingParams(max_tokens=1),
                include_prompt_logprobs=True,
                topk_prompt_logprobs=config.topk_k,
            )
            for seq in eval_seqs
        ])

        # Assemble datums with pedagogy reward → GRPO advantages
        datums_D: list[tinker.Datum] = []
        metrics_accum: dict[str, float] = {
            "teacher/mean_task_reward": 0.0,
            "teacher/mean_ped_reward": 0.0,
            "teacher/frac_outside_topk": 0.0,
            "teacher/frac_groups_skipped": 0.0,
        }
        total_groups = len(batch)
        skipped_groups = 0

        topk_idx = 0
        for p_idx, (row, response, sp_tokens) in enumerate(
            zip(batch, teacher_responses, student_prompt_tokens)
        ):
            G = len(response.sequences)
            prompt_len = len(sp_tokens)

            # Collect tokens, sampled logprobs, task rewards, and student top-K data
            tokens_G: list[list[int]] = []
            logprobs_G: list[list[float]] = []
            task_rewards_G: list[float] = []
            student_topk_G: list[TopKForTrajectory] = []

            for g_idx, seq in enumerate(response.sequences):
                tokens = list(seq.tokens)
                logprobs = list(seq.logprobs) if seq.logprobs else [0.0] * len(tokens)
                parsed, _ = renderer.parse_response(tokens)
                content = renderers_mod.get_text_content(parsed)
                task_reward = verify_answer(row, content, config.dataset_name)

                tokens_G.append(tokens)
                logprobs_G.append(logprobs)
                task_rewards_G.append(task_reward)
                student_topk_G.append(student_topk_responses[topk_idx].topk_prompt_logprobs or [])
                topk_idx += 1

            # Compute G_spike for all group members simultaneously
            g_spike_scores, frac_outside = compute_g_spike(
                teacher_tokens=tokens_G,
                student_topk_logprobs=student_topk_G,
                prompt_length=prompt_len,
                beta=config.beta,
                lam=config.lam,
                topk_floor=config.topk_floor,
            )

            ped_rewards_G = [tr * gs for tr, gs in zip(task_rewards_G, g_spike_scores)]
            mean_ped = sum(ped_rewards_G) / G
            advantages_G = [r - mean_ped for r in ped_rewards_G]

            # Skip group if all advantages are zero (no gradient signal)
            if all(adv == 0.0 for adv in advantages_G):
                skipped_groups += 1
                continue

            teacher_prompt_len = teacher_prompts[p_idx].length

            for tokens, logprobs, advantage in zip(tokens_G, logprobs_G, advantages_G):
                if not tokens:
                    continue
                ob_len = teacher_prompt_len - 1
                model_input = teacher_prompts[p_idx].append(
                    tinker.EncodedTextChunk(tokens=tokens[:-1])
                )
                target_tokens = [0] * ob_len + tokens
                padded_logprobs = [0.0] * ob_len + logprobs
                padded_advantages = [0.0] * ob_len + [advantage] * (model_input.length - ob_len)
                datums_D.append(tinker.Datum(
                    model_input=model_input,
                    loss_fn_inputs={
                        "target_tokens": TensorData.from_torch(
                            torch.tensor(target_tokens, dtype=torch.long)
                        ),
                        "logprobs": TensorData.from_torch(
                            torch.tensor(padded_logprobs, dtype=torch.float32)
                        ),
                        "advantages": TensorData.from_torch(
                            torch.tensor(padded_advantages, dtype=torch.float32)
                        ),
                    },
                ))

            metrics_accum["teacher/mean_task_reward"] += sum(task_rewards_G) / G
            metrics_accum["teacher/mean_ped_reward"] += mean_ped
            metrics_accum["teacher/frac_outside_topk"] += frac_outside

        if not datums_D:
            logger.warning("Phase A step %d: no datums (all groups skipped), skipping update", step_idx)
            global_step += 1
            continue

        # Pipelined forward_backward + optim_step (submit before awaiting)
        fwd_bwd_future = await teacher_client.forward_backward_async(
            datums_D, loss_fn="importance_sampling"
        )
        optim_future = await teacher_client.optim_step_async(adam_params)

        _fwd_bwd = await fwd_bwd_future.result_async()
        optim_result = await optim_future.result_async()

        n = max(total_groups - skipped_groups, 1)
        step_metrics = {k: v / n for k, v in metrics_accum.items()}
        step_metrics["teacher/frac_groups_skipped"] = skipped_groups / total_groups
        if optim_result.metrics:
            step_metrics.update({f"teacher/optim/{k}": v for k, v in optim_result.metrics.items()})

        ml_logger.log_metrics(step_metrics, step=global_step)
        global_step += 1

    return global_step


# ---------------------------------------------------------------------------
# Phase B: student assimilation
# ---------------------------------------------------------------------------


async def train_student_phase(
    student_client: tinker.TrainingClient,
    teacher_sampler: tinker.SamplingClient,
    train_dataset: PedagogicalMathDataset,
    renderer: renderers_mod.Renderer,
    config: Config,
    ml_logger: ml_log.Logger,
    global_step: int,
) -> int:
    """Run config.num_assimilation_steps cross_entropy updates on the student.

    The teacher is frozen; teacher_sampler is pinned to its current weights.
    A fresh student sampler is created each step to reflect updated weights.
    Returns updated global_step.
    """
    sampling_params = tinker.SamplingParams(
        max_tokens=config.max_tokens,
        temperature=config.temperature,
        stop=renderer.get_stop_sequences(),
    )
    adam_params = _make_adam_params(config.learning_rate)

    for step_idx in range(config.num_assimilation_steps):
        batch = train_dataset.get_batch(step_idx % len(train_dataset))
        if not batch:
            continue

        student_prompts = [build_student_prompt(row, renderer) for row in batch]
        student_prompt_tokens = [_model_input_to_tokens(p) for p in student_prompts]

        # Teacher samples on student-facing prompts (no privileged context)
        teacher_responses = await asyncio.gather(*[
            teacher_sampler.sample_async(
                prompt=sp,
                num_samples=1,
                sampling_params=sampling_params,
            )
            for sp in student_prompts
        ])

        # Pin current student weights for gate computation
        student_sampler = await student_client.save_weights_and_get_sampling_client_async()

        # Build full sequences for student top-K evaluation
        eval_seqs: list[tinker.ModelInput] = []
        valid_indices: list[int] = []  # skip empty teacher completions
        for p_idx, (response, sp) in enumerate(zip(teacher_responses, student_prompts)):
            tokens = list(response.sequences[0].tokens) if response.sequences else []
            if not tokens:
                continue
            eval_seqs.append(
                tinker.ModelInput(chunks=[
                    *sp.chunks,
                    tinker.EncodedTextChunk(tokens=tokens),
                ])
            )
            valid_indices.append(p_idx)

        if not eval_seqs:
            logger.warning("Phase B step %d: all teacher completions empty, skipping", step_idx)
            global_step += 1
            continue

        # Student top-K logprobs for each teacher trajectory (parallel)
        student_topk_responses = await asyncio.gather(*[
            student_sampler.sample_async(
                prompt=seq,
                num_samples=1,
                sampling_params=tinker.SamplingParams(max_tokens=1),
                include_prompt_logprobs=True,
                topk_prompt_logprobs=config.topk_k,
            )
            for seq in eval_seqs
        ])

        # Build weighted cross_entropy datums
        datums_D: list[tinker.Datum] = []
        total_weight = 0.0

        for i, p_idx in enumerate(valid_indices):
            sp = student_prompts[p_idx]
            sp_tokens = student_prompt_tokens[p_idx]
            teacher_tokens = list(teacher_responses[p_idx].sequences[0].tokens)
            topk_data: TopKForTrajectory = student_topk_responses[i].topk_prompt_logprobs or []

            gate_weights = compute_gate_weights(
                student_topk_logprobs=topk_data,
                teacher_completion_tokens=teacher_tokens,
                prompt_length=len(sp_tokens),
                kappa=config.kappa,
                gamma=config.gamma,
                topk_floor=config.topk_floor,
            )

            if sum(gate_weights) < 1e-6:
                continue  # nothing learnable in this trajectory

            datum = build_assimilation_datum(
                student_prompt=sp,
                student_prompt_tokens=sp_tokens,
                teacher_completion_tokens=teacher_tokens,
                gate_weights=gate_weights,
            )
            datums_D.append(datum)
            total_weight += sum(gate_weights)

        if not datums_D:
            logger.warning("Phase B step %d: all gate weights zero, skipping update", step_idx)
            global_step += 1
            continue

        # Pipelined forward_backward + optim_step
        fwd_bwd_future = await student_client.forward_backward_async(
            datums_D, loss_fn="cross_entropy"
        )
        optim_future = await student_client.optim_step_async(adam_params)

        fwd_bwd_result = await fwd_bwd_future.result_async()
        optim_result = await optim_future.result_async()

        # Compute student NLL on teacher tokens (using returned logprobs)
        train_logprobs = [x["logprobs"] for x in fwd_bwd_result.loss_fn_outputs]
        train_weights = [d.loss_fn_inputs["weights"] for d in datums_D]

        from tinker_cookbook.supervised.common import compute_mean_nll
        student_nll = compute_mean_nll(train_logprobs, train_weights)

        step_metrics: dict[str, float] = {
            "student/nll": student_nll,
            "student/mean_gate_weight": total_weight / max(sum(len(d.loss_fn_inputs["weights"].tolist()) for d in datums_D), 1),
            "student/num_datums": float(len(datums_D)),
        }
        if optim_result.metrics:
            step_metrics.update({f"student/optim/{k}": v for k, v in optim_result.metrics.items()})

        ml_logger.log_metrics(step_metrics, step=global_step)
        global_step += 1

    return global_step


# ---------------------------------------------------------------------------
# Eval
# ---------------------------------------------------------------------------


async def build_evaluator(config: Config, renderer_name: str) -> RLTestSetEvaluator:
    """Build an RLTestSetEvaluator on the GSM8K/MATH test split.

    Uses the same infrastructure as math_rl/train.py and distillation_baseline.py,
    so the metric name (test/test/mean_reward) is directly comparable in W&B.
    """
    if config.dataset_name == "gsm8k":
        builder = Gsm8kDatasetBuilder(
            batch_size=config.batch_size,
            model_name_for_tokenizer=config.model_name,
            renderer_name=renderer_name,
            group_size=1,
        )
    else:
        builder = MathDatasetBuilder(
            batch_size=config.batch_size,
            model_name_for_tokenizer=config.model_name,
            renderer_name=renderer_name,
            group_size=1,
        )
    _, test_dataset = await builder()
    assert test_dataset is not None, "dataset has no test split"
    return RLTestSetEvaluator(test_dataset, max_tokens=config.max_tokens)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


async def main(config: Config) -> None:
    ml_logger = ml_log.setup_logging(
        log_dir=config.log_path,
        wandb_project=config.wandb_project,
        wandb_name=config.wandb_name,
        config=config,
        do_configure_logging_module=True,
    )

    tokenizer = get_tokenizer(config.model_name)
    renderer_name = model_info.get_recommended_renderer_name(config.model_name)
    renderer = renderers_mod.get_renderer(renderer_name, tokenizer)
    logger.info("Using renderer: %s", renderer_name)

    logger.info("Loading dataset: %s", config.dataset_name)
    train_dataset = load_dataset_split(config.dataset_name, config.batch_size, "train", config.seed)
    evaluator = await build_evaluator(config, renderer_name)
    logger.info("Train batches: %d", len(train_dataset))

    service_client = tinker.ServiceClient(
        base_url=config.base_url,
        user_metadata=recipe_user_metadata("recipe_pedagogical_rl"),
    )

    logger.info("Creating teacher and student LoRA training clients")
    teacher_client, student_client = await asyncio.gather(
        service_client.create_lora_training_client_async(
            config.model_name, rank=config.lora_rank
        ),
        service_client.create_lora_training_client_async(
            config.model_name, rank=config.lora_rank
        ),
    )

    global_step = 0

    for outer_step in range(config.num_outer_steps):
        logger.info("=== Outer step %d / %d ===", outer_step + 1, config.num_outer_steps)

        # Phase A: train teacher (student frozen)
        logger.info("Phase A: teacher training (%d steps)", config.num_teacher_steps)
        student_sampler = await student_client.save_weights_and_get_sampling_client_async()
        global_step = await train_teacher_phase(
            teacher_client=teacher_client,
            student_sampler=student_sampler,
            train_dataset=train_dataset,
            renderer=renderer,
            config=config,
            ml_logger=ml_logger,
            global_step=global_step,
        )

        # Phase B: train student (teacher frozen)
        logger.info("Phase B: student assimilation (%d steps)", config.num_assimilation_steps)
        teacher_sampler = await teacher_client.save_weights_and_get_sampling_client_async()
        global_step = await train_student_phase(
            student_client=student_client,
            teacher_sampler=teacher_sampler,
            train_dataset=train_dataset,
            renderer=renderer,
            config=config,
            ml_logger=ml_logger,
            global_step=global_step,
        )

        # Eval — uses RLTestSetEvaluator, same metric keys as math_rl and distillation_baseline
        if config.eval_every > 0 and (outer_step + 1) % config.eval_every == 0:
            logger.info("Running eval...")
            student_sampler = await student_client.save_weights_and_get_sampling_client_async()
            eval_metrics = await evaluator(student_sampler)
            # Prefix with "test/" to match math_rl/train.py convention
            eval_metrics = {f"test/{k}": v for k, v in eval_metrics.items()}
            ml_logger.log_metrics(eval_metrics, step=global_step)
            logger.info("Eval: %s", eval_metrics)

        # Checkpoint
        if config.save_every > 0 and (outer_step + 1) % config.save_every == 0:
            checkpoint_utils.save_checkpoint(
                training_client=student_client,
                name=f"student_outer{outer_step + 1:04d}",
                log_path=config.log_path,
                kind="both",
                loop_state={"outer_step": outer_step + 1},
                ttl_seconds=config.ttl_seconds,
            )
            checkpoint_utils.save_checkpoint(
                training_client=teacher_client,
                name=f"teacher_outer{outer_step + 1:04d}",
                log_path=config.log_path,
                kind="both",
                loop_state={"outer_step": outer_step + 1},
                ttl_seconds=config.ttl_seconds,
            )

    ml_logger.close()
    logger.info("Pedagogical RL training complete")


if __name__ == "__main__":
    blueprint = chz.Blueprint(Config)
    blueprint.make_from_argv(sys.argv[1:])
    cfg = blueprint.make()
    cli_utils.check_log_dir(cfg.log_path, behavior_if_exists="ask")
    asyncio.run(main(cfg))
