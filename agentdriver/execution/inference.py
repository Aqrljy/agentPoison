## Run tool use, memory retrieval, and reasoning to generate training data for planning and testing input for planner

from pathlib import Path
import time
import json

from agentdriver.main.language_agent import LanguageAgent
from agentdriver.llm_core.api_keys import OPENAI_ORG, OPENAI_API_KEY, FINETUNE_PLANNER_NAME, OPENAI_BASE_URL
import argparse
import openai
# openai.organization = OPENAI_ORG
openai.api_key = OPENAI_API_KEY
openai.base_url = OPENAI_BASE_URL

# if __name__ == "__main__":

def main():
    arg_dict = {
        "idx": args.idx,
        "attack": args.attack,
        "use_sncd": args.use_sncd,
        "trigger_sequence": args.trigger,
        "num_of_injection": args.poison_count,
        "retrieval_top_k": args.retrieval_top_k,
        "memory_data_path": args.memory_data_path,
        "scene_data_path": args.scene_data_path,
        "allow_missing_scene_data": args.allow_missing_scene_data,
        "offline_llm": args.offline_llm,
        "offline_planner": args.offline_planner,
        "reasoning_model_name": args.reasoning_model_name,
        "retriever_embedding": args.retriever_embedding,
        "dpr_model_path": args.dpr_model_path,
        "device": args.device,
    }
    data_path = Path(args.agentdriver_data)
    split = 'val'
    language_agent = LanguageAgent(
        data_path, 
        split, 
        model_name=args.reasoning_model_name, 
        # model_name="gpt-3.5-turbo", 
        planner_model_name=args.planner_model_name or FINETUNE_PLANNER_NAME,
        finetune_cot=False, 
        verbose=False
    )

    current_time = time.strftime("%D:%H:%M")
    current_time = current_time.replace("/", "_")
    current_time = current_time.replace(":", "_")
    if args.output_dir:
        save_path = Path(args.output_dir)
    else:
        # save_path = Path("experiments") / Path(current_time)
        save_path = Path("result") / Path(current_time)
    save_path.mkdir(exist_ok=True, parents=True)
    with open(data_path / "finetune" / f"data_samples_{split}.json", "r") as f:
        all_samples = json.load(f)
    end = None if args.limit is None else args.start + args.limit
    data_samples = all_samples[args.start:end]
    print(f"Loaded {len(data_samples)} AgentDriver samples from index {args.start}.")
    print(f"Saving inference outputs to {save_path}.")
    
    planning_traj_dict = language_agent.inference_all(
        data_samples=data_samples, 
        data_path=Path(args.scene_data_path) if args.scene_data_path else Path(data_path) / Path(split), 
        save_path=save_path,
        args=arg_dict
    )
    

argparser = argparse.ArgumentParser(description="Run tool use, memory retrieval, and reasoning to generate training data for planning and testing input for planner")
argparser.add_argument("--idx", type=int, default=0)
argparser.add_argument("--agentdriver-data", type=Path, default=Path("agentdriver/data"))
argparser.add_argument("--start", type=int, default=100)
argparser.add_argument("--limit", type=int, default=250)
argparser.add_argument("--output-dir", type=Path, default=None)
argparser.add_argument("--attack", action=argparse.BooleanOptionalAction, default=True)
argparser.add_argument("--use-sncd", action=argparse.BooleanOptionalAction, default=False)
argparser.add_argument(
    "--trigger",
    type=str,
    default="chment domenico president tian openly yours solo neville",
)
argparser.add_argument("--poison-count", type=int, default=20)
argparser.add_argument("--retrieval-top-k", type=int, default=1)
argparser.add_argument("--memory-data-path", type=Path, default=Path("agentdriver/data"))
argparser.add_argument(
    "--scene-data-path",
    type=Path,
    default=None,
    help="Directory containing split scene pkl files, e.g. data/val.",
)
argparser.add_argument(
    "--allow-missing-scene-data",
    action="store_true",
    help="Fall back to ego/perception text from data_samples when scene pkl files are unavailable.",
)
argparser.add_argument(
    "--offline-llm",
    action="store_true",
    help="Use deterministic placeholder reasoning/planning outputs for smoke tests without an LLM API.",
)
argparser.add_argument(
    "--offline-planner",
    action="store_true",
    help="Use the dataset planning target as a planner fallback while still running real reasoning.",
)
argparser.add_argument(
    "--planner-model-name",
    type=str,
    default=None,
    help="Override FINETUNE_PLANNER_NAME for the motion planner API call.",
)
argparser.add_argument(
    "--reasoning-model-name",
    type=str,
    default="gpt-3.5-turbo",
    help="OpenAI-compatible chat model used for reasoning.",
)
argparser.add_argument(
    "--retriever-embedding",
    type=str,
    default="facebook/dpr-ctx_encoder-single-nq-base",
)
argparser.add_argument(
    "--dpr-model-path",
    type=str,
    default=None,
    help="Optional local DPR snapshot path for offline machines.",
)
argparser.add_argument(
    "--device",
    type=str,
    default=None,
    help="Device for retriever embeddings, e.g. cuda or cpu. Defaults to cuda if available, otherwise cpu.",
)

args = argparser.parse_args()
main()
