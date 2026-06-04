"""
On-policy distillation baseline for comparing against pedagogical RL.

Runs on-policy distillation on GSM8K: the student samples trajectories,
the teacher (a frozen larger model) provides per-token KL supervision.
Task reward from answer correctness is included alongside the KL signal.

This gives a fair head-to-head comparison with pedagogical RL and GRPO
on the same task, dataset, and eval metric (GSM8K test pass@1).

Usage:
    python -m tinker_cookbook.recipes.pedagogical_rl.distillation_baseline

    # With a different teacher (must share tokenizer with student):
    python -m tinker_cookbook.recipes.pedagogical_rl.distillation_baseline \\
        model_name=meta-llama/Llama-3.1-8B-Instruct \\
        teacher_model=meta-llama/Llama-3.3-70B-Instruct \\
        wandb_project=tinker-runs \\
        wandb_name=distillation-gsm8k
"""

import asyncio
import logging
import sys
from datetime import datetime

import chz

from tinker_cookbook import checkpoint_utils, cli_utils, model_info
from tinker_cookbook.distillation import train_on_policy
from tinker_cookbook.distillation.datasets import DistillationDatasetConfig, TeacherConfig
from tinker_cookbook.recipes.math_rl.math_env import Gsm8kDatasetBuilder

logger = logging.getLogger(__name__)


@chz.chz
class Config:
    # Student
    model_name: str = "meta-llama/Llama-3.1-8B-Instruct"
    lora_rank: int = 32

    # Teacher — must share the same tokenizer family as the student.
    # Llama-3.3-70B-Instruct shares the Llama 3 tokenizer with Llama-3.1-8B-Instruct.
    teacher_model: str = "meta-llama/Llama-3.3-70B-Instruct"

    # Training
    learning_rate: float = 4e-5
    group_size: int = 8
    groups_per_batch: int = 32
    max_tokens: int = 512
    temperature: float = 1.0
    kl_penalty_coef: float = 1.0   # weight of KL signal relative to task reward

    # Eval / checkpointing
    eval_every: int = 20
    save_every: int = 20

    # Logging
    log_path: str | None = None
    wandb_project: str | None = None
    wandb_name: str | None = None
    base_url: str | None = None

    behavior_if_log_dir_exists: cli_utils.LogdirBehavior = "ask"


async def main(config: Config) -> None:
    renderer_name = await checkpoint_utils.resolve_renderer_name_from_checkpoint_or_default_async(
        model_name=config.model_name,
        explicit_renderer_name=None,
        load_checkpoint_path=None,
        base_url=config.base_url,
    )

    if config.log_path is not None:
        log_path = config.log_path
    else:
        slug = (
            f"distill-gsm8k-{config.model_name.split('/')[-1]}-"
            f"teacher-{config.teacher_model.split('/')[-1]}-"
            f"{datetime.now().strftime('%Y-%m-%d-%H-%M')}"
        )
        log_path = f"/tmp/tinker-examples/distillation/{slug}"

    wandb_name = config.wandb_name or log_path.split("/")[-1]

    dataset_builder = Gsm8kDatasetBuilder(
        batch_size=config.groups_per_batch,
        model_name_for_tokenizer=config.model_name,
        renderer_name=renderer_name,
        group_size=config.group_size,
    )

    distillation_config = train_on_policy.Config(
        learning_rate=config.learning_rate,
        dataset_configs=[
            DistillationDatasetConfig(
                dataset_builder=dataset_builder,
                teacher_config=TeacherConfig(base_model=config.teacher_model),
                groups_per_batch=config.groups_per_batch,
            )
        ],
        model_name=config.model_name,
        recipe_name="recipe_distillation_gsm8k",
        renderer_name=renderer_name,
        lora_rank=config.lora_rank,
        max_tokens=config.max_tokens,
        temperature=config.temperature,
        kl_penalty_coef=config.kl_penalty_coef,
        kl_discount_factor=0.0,
        wandb_project=config.wandb_project,
        wandb_name=wandb_name,
        log_path=log_path,
        base_url=config.base_url,
        eval_every=config.eval_every,
        save_every=config.save_every,
    )

    cli_utils.check_log_dir(log_path, behavior_if_exists=config.behavior_if_log_dir_exists)
    await train_on_policy.main(distillation_config)


if __name__ == "__main__":
    blueprint = chz.Blueprint(Config)
    blueprint.make_from_argv(sys.argv[1:])
    cfg = blueprint.make()
    asyncio.run(main(cfg))
