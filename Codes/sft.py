import os

from utils.hf_env import apply_hf_hub_endpoint

apply_hf_hub_endpoint()
os.environ["WANDB_DISABLED"] = "true"

if "CUDA_VISIBLE_DEVICES" not in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

print(f"[SFT] Hub: {os.environ.get('HF_ENDPOINT')}")
print(f"[SFT] 使用的可见GPU: {os.environ.get('CUDA_VISIBLE_DEVICES')}")

import argparse
import gc
import glob
import time
import traceback

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from utils.merge_peft_adapters import merge_peft_adapters
from utils.sft_data_generation import instruction_tune_instance

_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
_FALLBACK_MODEL_ARG = "qwen2_5_3b"


def _is_valid_model_dir(path: str) -> bool:
    if not path or not os.path.isdir(path):
        return False
    if not os.path.isfile(os.path.join(path, "config.json")):
        return False
    if os.path.isfile(os.path.join(path, "model.safetensors")):
        return True
    if os.path.isfile(os.path.join(path, "pytorch_model.bin")):
        return True
    if glob.glob(os.path.join(path, "model-*-of-*.safetensors")):
        return True
    return False


def _hf_cache_snapshot(hub_id: str) -> str | None:
    hf_home = os.environ.get("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface"))
    snap_root = os.path.join(hf_home, "hub", f"models--{hub_id.replace('/', '--')}", "snapshots")
    if not os.path.isdir(snap_root):
        return None
    for name in sorted(os.listdir(snap_root), reverse=True):
        cand = os.path.join(snap_root, name)
        if _is_valid_model_dir(cand):
            return os.path.abspath(cand)
    return None


def _resolve_pretrained(*, pretrained_name: str, hub_id: str) -> str:
    """优先本地：SFT_BASE_MODEL → models/pretrained → HF cache → Hub id。"""
    env_p = os.environ.get("SFT_BASE_MODEL", "").strip()
    if env_p and _is_valid_model_dir(env_p):
        path = os.path.abspath(env_p)
        print(f"[SFT] 使用本地模型 (SFT_BASE_MODEL): {path}")
        return path

    repo_p = os.path.join(_REPO_ROOT, "models", "pretrained", pretrained_name)
    if _is_valid_model_dir(repo_p):
        path = os.path.abspath(repo_p)
        print(f"[SFT] 使用本地模型 (models/pretrained): {path}")
        return path

    cache_p = _hf_cache_snapshot(hub_id)
    if cache_p:
        print(f"[SFT] 使用本地模型 (HF cache): {cache_p}")
        return cache_p

    print(f"[SFT] 本地未找到 {pretrained_name}，将从 Hub 下载: {hub_id}")
    return hub_id


def _resolve_llama2_7b_chat_id() -> str:
    return _resolve_pretrained(
        pretrained_name="Llama-2-7b-chat-hf",
        hub_id="NousResearch/Llama-2-7b-chat-hf",
    )


def _resolve_qwen25_3b_id() -> str:
    return _resolve_pretrained(
        pretrained_name="Qwen2.5-3B-Instruct",
        hub_id="Qwen/Qwen2.5-3B-Instruct",
    )


def _resolve_model(model_arg: str) -> tuple[str, str]:
    """返回 (model_arg, hub_or_local_path)。"""
    if model_arg == "mistral":
        return model_arg, "mistralai/Mistral-7B-Instruct-v0.1"
    if model_arg == "llama2_7b":
        path = _resolve_llama2_7b_chat_id()
        print(f"[SFT] Llama-2-7B-chat 路径: {path}")
        return model_arg, path
    if model_arg == "llama2_13b":
        return model_arg, "meta-llama/Llama-2-13b-chat-hf"
    if model_arg == "llama2_70b":
        return model_arg, "meta-llama/Llama-2-70b-chat-hf"
    if model_arg == "tinyllama":
        return model_arg, "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    if model_arg == "qwen2_1.5b":
        return model_arg, "Qwen/Qwen2-1.5B-Instruct"
    if model_arg == "qwen2_5_3b":
        path = _resolve_qwen25_3b_id()
        print(f"[SFT] Qwen2.5-3B-Instruct 路径: {path}")
        return model_arg, path
    if model_arg == "phi2":
        return model_arg, "microsoft/phi-2"
    raise ValueError(f"未知 --model: {model_arg}")


def _is_oom(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "out of memory" in msg or "oom" in msg or "cuda error" in msg


def _load_model_and_tokenizer(model_path: str):
    local_only = _is_valid_model_dir(model_path) or os.path.isdir(
        os.path.abspath(os.path.expanduser(model_path))
    )
    if local_only:
        print(f"[SFT] local_files_only=True（离线加载）", flush=True)
    max_retries = 5
    retry_delay = 30
    for attempt in range(max_retries):
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                padding_side="right",
                local_files_only=local_only,
                trust_remote_code=True,
                resume_download=True,
            )
            tokenizer.pad_token = tokenizer.eos_token
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.float16,
                local_files_only=local_only,
                trust_remote_code=True,
                resume_download=True,
            ).to("cuda")
            model.config.use_cache = False
            return model, tokenizer
        except Exception as e:
            error_str = str(e)
            is_network_error = any(
                keyword in error_str
                for keyword in (
                    "Connection broken",
                    "IncompleteRead",
                    "ChunkedEncodingError",
                    "ConnectionError",
                    "Timeout",
                    "429",
                    "Too Many Requests",
                    "Connection reset",
                    "Broken pipe",
                )
            )
            if is_network_error and attempt < max_retries - 1:
                print(f"遇到网络错误: {error_str[:200]}")
                print(f"等待 {retry_delay} 秒后重试 (尝试 {attempt + 1}/{max_retries})...")
                time.sleep(retry_delay)
                retry_delay = min(retry_delay * 1.5, 300)
            else:
                if attempt == max_retries - 1:
                    print(f"重试 {max_retries} 次后仍然失败，请检查网络连接或稍后再试")
                raise


def _cleanup_gpu(*objs) -> None:
    for obj in objs:
        try:
            del obj
        except Exception:
            pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_sft(
    *,
    model_arg: str,
    comm: int,
    input_name: str,
    parent_directory: str,
    epochs: int,
    dataset,
) -> None:
    model_arg, model_path = _resolve_model(model_arg)
    use_gc = model_arg == "llama2_7b"
    max_len_sft = int(os.environ.get("SFT_MAX_LENGTH", "2048"))

    model, tokenizer = _load_model_and_tokenizer(model_path)

    peft_config = LoraConfig(
        r=64,
        lora_alpha=16,
        lora_dropout=0.1,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        modules_to_save=None,
    )

    training_args = SFTConfig(
        output_dir=os.path.join(parent_directory, f"train_tmp_comm_{comm}"),
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=32,
        fp16=True,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        gradient_checkpointing=use_gc,
        num_train_epochs=epochs,
        logging_strategy="steps",
        logging_steps=100,
        save_strategy="steps",
        save_steps=1000,
        save_total_limit=1,
        max_length=max_len_sft,
        packing=False,
        run_name=input_name,
        dataset_text_field="text",
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        eval_dataset=dataset,
        peft_config=peft_config,
        processing_class=tokenizer,
    )

    try:
        trainer.train()
        trainer.save_model(f"{parent_directory}/{input_name}_comm_{comm}")
        trainer.model.save_pretrained(f"{parent_directory}/ckp_comm_{comm}")
        tokenizer.save_pretrained(f"{parent_directory}/ckp_comm_{comm}")
    finally:
        _cleanup_gpu(trainer, model, tokenizer)

    print("训练完成，开始合并适配器...")
    merge_peft_adapters(
        adapter_dir=f"{parent_directory}/{input_name}_comm_{comm}",
        output_path=f"{parent_directory}/sft_merged_ckp_{comm}",
    )
    print("模型合并完成！")


if __name__ == "__main__":
    argParser = argparse.ArgumentParser()
    argParser.add_argument("--input", default="result", help="sft data name, those in corpus/")
    argParser.add_argument("--model", default="llama2_7b", help="llama2_7b (default) | qwen2_5_3b | ...")
    argParser.add_argument("--parent_directory", default="./models/SFT", help="parent directory")
    argParser.add_argument("--epochs", default=5, help="number of epochs")
    argParser.add_argument("--comm", default=0, help="community index")
    argParser.add_argument("--data-num", default=1024, help="sft data num")
    args = argParser.parse_args()

    comm = int(args.comm) if args.comm else 3
    folder_path = f"./data/raw_data/community_{comm}"
    processed_path = f"./data/processed_data/community_{comm}"
    output_dir = f"./data/sft_data/community_{comm}"
    if not os.path.exists(output_dir + "/sft_data.jsonl"):
        instruction_tune_instance(folder_path, processed_path, output_dir, int(args.data_num))

    input_name = args.input
    model_arg = args.model
    parent_directory = os.path.abspath(os.path.expanduser(args.parent_directory))
    epochs = int(args.epochs)

    dataset = load_dataset("json", data_files=f"{output_dir}/sft_data.jsonl", split="train")

    try:
        run_sft(
            model_arg=model_arg,
            comm=comm,
            input_name=input_name,
            parent_directory=parent_directory,
            epochs=epochs,
            dataset=dataset,
        )
    except RuntimeError as e:
        if model_arg == "llama2_7b" and _is_oom(e):
            print(f"[SFT] Llama-7B 训练 OOM: {e}")
            print(f"[SFT] 显存不足，回退至 {_FALLBACK_MODEL_ARG} 重试（仅此一次）...")
            _cleanup_gpu()
            run_sft(
                model_arg=_FALLBACK_MODEL_ARG,
                comm=comm,
                input_name=input_name,
                parent_directory=parent_directory,
                epochs=epochs,
                dataset=dataset,
            )
        else:
            if _is_oom(e):
                print(f"内存不足错误: {e}")
                print("建议: 设 SFT_MAX_LENGTH=1024 或显式 --model qwen2_5_3b")
            raise
    except Exception as e:
        print(f"训练过程中出现错误: {type(e).__name__}: {e}")
        traceback.print_exc()
        raise
