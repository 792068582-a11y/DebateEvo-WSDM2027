import os
import sys

# 确保以脚本方式运行时可以找到项目内的 utils 等包
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 必须在首次 import huggingface_hub（含 datasets/transformers 间接导入）之前调用。
from utils.hf_env import apply_hf_hub_endpoint

apply_hf_hub_endpoint()

from datasets import Dataset
from trl import DPOConfig, DPOTrainer
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, pipeline
import torch.distributed as dist
import pandas as pd
import torch
from torch import nn
import numpy as np
from peft import (
    LoraConfig,
    get_peft_model,
)
from peft import PeftModel
import glob
import json
from models.discriminator import (
    build_detector,
    detector_ckpt_candidates,
    detector_ckpt_name,
    detector_type_from_config,
    train_discrim,
    test_discrim,
)
from models.generator import Generator
from utils.dataset import Twibot22
from data.raw_data.preprocess import extract_tweets_1, tweets_embedding
from models.feature_extrator import Feature_extractor
from utils.prompt_tempate import find_user_neighbors, llama_prompt
from utils.merge_peft_adapters import merge_peft_adapters
from utils.rewrite_bot_tweet import rewrite_all_bot_tweets, get_free_gpus, _process_new_text_evo_style
from torch.multiprocessing import Process, Queue, set_start_method, Manager
import torch.nn.functional as F
import random
from tqdm import tqdm
import re
import shutil
import gc
import traceback
from concurrent.futures import ThreadPoolExecutor
from utils.dpo_pool import (
    build_uid_alias_index as _build_uid_alias_index,
    canon_uid_in_label_index as _canon_uid_in_label_index,
    lookup_debate_for_uid as _lookup_debate_for_uid,
    norm_uid_key as _norm_uid_key,
    resolve_pool_uids_for_dpo as _resolve_pool_uids_for_dpo,
    twibot_numeric_uid_tail as _twibot_numeric_uid_tail,
)
from utils.runtime_gpu import (
    choose_rewrite_gpu_ids as _choose_rewrite_gpu_ids,
    configure_devices as _configure_devices,
    cuda_device_free_bytes as _cuda_device_free_bytes,
    disable_trainer_data_parallel as _disable_trainer_data_parallel,
    log_gpu_processes as _log_gpu_processes,
    prepare_dpo_trainer_args as _prepare_dpo_trainer_args,
    release_parent_cuda as _release_parent_cuda,
    retain_gpus_for_7b as _retain_gpus_for_7b,
    pick_generator_device_for_llm as _pick_generator_device_for_llm,
    run_symbolic_stage_subprocess as _run_symbolic_stage_subprocess,
)
from utils.train_resume import (
    auto_resume_enabled as _auto_resume_enabled,
    build_resume_context as _build_resume_context,
    format_stage_status_table as _format_stage_status_table,
    load_detector_checkpoint as _load_detector_checkpoint,
    load_dpo_dataset_file as _load_dpo_dataset_file,
    load_human_gate_artifact as _load_human_gate_artifact,
    restore_all_inputs_for_epochs as _restore_all_inputs_for_epochs,
)
from utils.train_trace import (
    export_symbolic_style_jsonl as _export_symbolic_style_jsonl,
    print_evobot_dpo_traces as _print_evobot_dpo_traces,
    print_symbolic_dpo_preference_stats as _print_symbolic_dpo_preference_stats,
)
from utils.symbolic_stage_runner import (
    _free_cuda_for_symbolic_stage,
    run_symbolic_stage_with_offload,
)

os.environ["WANDB_DISABLED"]="true"
# os.environ["WANDB_DISABLED"]="true"

PRECISION_MAPPING = {16: torch.float16, 32: torch.float32, 64: torch.float64}

with open("./config.json", "r") as config_file:
    config = json.load(config_file)


def _hydrate_api_key_from_config(cfg: dict) -> None:
    """配置里已有 api_key 时写入进程环境。不打印密钥。"""
    for section in ("salf_debate", "salf_symbolic"):
        block = cfg.get(section) if isinstance(cfg.get(section), dict) else {}
        key = block.get("api_key") if isinstance(block, dict) else None
        env_name = str((block or {}).get("api_key_env") or "DEEPSEEK_API_KEY")
        if isinstance(key, str) and key.strip():
            if not os.environ.get(env_name, "").strip():
                os.environ[env_name] = key.strip()
            print(f"[init] {env_name} 来自 config.json:{section}.api_key，已装入环境，不打印密钥", flush=True)
            return
    print("[init] config.json 中没有可用的 api_key", flush=True)


_hydrate_api_key_from_config(config)

# TARGET_COMM 环境变量优先；未设置时使用 config.json 的 community（默认 1）
if os.environ.get("TARGET_COMM", "").strip():
    COMM = int(os.environ["TARGET_COMM"])
else:
    COMM = int(config.get("community", 1))

processed_data_folder = f"./data/processed_data/community_{COMM}/"
bot_processed_data = f"./data/processed_data/community_{COMM}/"
raw_data_folder = f"./data/raw_data/community_{COMM}/"
detector_folder = "./models/Detector/"
# 按当前空闲显存自动选卡（不固定 cuda:0/1）；双卡够用时 7B 与检测器分卡，否则单卡顺序执行。
# spawn 子进程会以 __mp_main__ 重新执行本文件；那时再探测显存会在每张卡上留下 CUDA 上下文。
generator_device = "cuda:0"
other_device = "cuda:0"
if __name__ == "__main__":
    generator_device, other_device = _configure_devices()


def _shutdown_mp_manager(manager) -> None:
    """关掉 Manager，避免它的 CUDA 上下文一直留到后面的 DPO。"""
    if manager is None:
        return
    try:
        manager.shutdown()
    except Exception as exc:
        print(f"[GPU] 关闭 multiprocessing.Manager 失败: {exc}", flush=True)

# Twibot22 期望 human_data 下存在这些张量；若缺失可自扁平备份目录自动补齐
_REQUIRED_HUMAN_PT = (
    "tweets_tensor.pt",
    "label.pt",
    "des_tensor.pt",
    "num_properties_tensor.pt",
    "cat_properties_tensor.pt",
    "edge_index.pt",
    "edge_type.pt",
    "train_idx.pt",
    "val_idx.pt",
    "test_idx.pt",
)

# GPU 并行与设备策略（默认更保守，避免双卡 24G OOM）
gpu_cfg = dict(config.get("gpu") or {})
os.environ["REWRITE_MAX_PARALLEL_GPUS"] = str(gpu_cfg.get("rewrite_max_parallel_gpus", 1))
os.environ["REWRITE_USE_ALL_VISIBLE_GPUS"] = (
    "1" if bool(gpu_cfg.get("rewrite_use_all_visible_gpus", False)) else "0"
)

# Rewrite 早停：EvoBot-main 无「失败率超阈值则中止剩余 bot」。设为 null 或不写 pipeline.rewrite_abort_failure_fraction 则不启用。
_pipe_rf = (config.get("pipeline") or {}).get("rewrite_abort_failure_fraction", "__unset__")
if _pipe_rf != "__unset__":
    if _pipe_rf is None:
        os.environ.pop("REWRITE_ABORT_FAILURE_RATIO", None)
    else:
        os.environ["REWRITE_ABORT_FAILURE_RATIO"] = str(float(_pipe_rf))

# 轻量调试开关：TRAIN_SMALL_RUN=1 时压缩关键阶段规模，便于验证链路与产物格式
if os.environ.get("TRAIN_SMALL_RUN", "").strip().lower() in ("1", "true", "yes"):
    config.setdefault("pipeline", {})
    config["pipeline"]["human_debate_max_calls"] = min(5, int(config["pipeline"].get("human_debate_max_calls", 5)))
    config.setdefault("salf_symbolic", {})
    config["salf_symbolic"]["max_samples"] = min(5, int(config["salf_symbolic"].get("max_samples", 5)))
    config.setdefault("generator_training", {})
    config["generator_training"]["epoch"] = 1
    print("[train] TRAIN_SMALL_RUN=1：已启用小规模调试（debate_max_calls=5, symbolic.max_samples=5, epoch=1）", flush=True)


def _strict_pipeline_enabled() -> bool:
    """
    治本模式：每个阶段必须成功，否则立即失败。
    默认开启，可通过 config.pipeline.strict_success=false 显式关闭。
    """
    pipe = config.get("pipeline") or {}
    return bool(pipe.get("strict_success", True))


def _allow_rewrite_fallback() -> bool:
    """
    重写失败回退原文是常见现象，默认允许继续流程。
    如需恢复“回退即失败”，可在 config.pipeline 中设置 allow_rewrite_fallback=false。
    """
    pipe = config.get("pipeline") or {}
    return bool(pipe.get("allow_rewrite_fallback", True))


def _resolve_bottom_k_pool_size(pipe: dict, epoch: int) -> int:
    """
    EXP-A1：Bottom-K Only 的 DPO 池大小 M，需与 A5 Debate Gate 版本对齐（意见.md 公平性）。
    优先级：bottom_k_pool_sizes_by_epoch > bottom_k_match_a5_gate_dir > bottom_k_pool_size。
    """
    sizes = pipe.get("bottom_k_pool_sizes_by_epoch")
    if isinstance(sizes, (list, tuple)) and len(sizes) > epoch:
        return int(sizes[epoch])
    if isinstance(sizes, (list, tuple)) and len(sizes) > 0:
        return int(sizes[-1])
    match_dir = pipe.get("bottom_k_match_a5_gate_dir")
    if match_dir:
        gate_path = os.path.join(str(match_dir).rstrip("/"), f"human_gate_{epoch}.json")
        if os.path.isfile(gate_path):
            with open(gate_path, "r", encoding="utf-8") as f:
                gate = json.load(f)
            uids = gate.get("debate_robot_uids") or []
            if uids:
                return len(uids)
    single = pipe.get("bottom_k_pool_size")
    if single is not None:
        return int(single)
    raise ValueError(
        f"[pipeline] human_gate_mode=bottom_k_only 需要 bottom_k_pool_sizes_by_epoch、"
        f"bottom_k_match_a5_gate_dir 或 bottom_k_pool_size（epoch={epoch}）"
    )


def _resolve_pretrained_dir(*relative_candidates):
    """在多个候选路径中查找含 config.json 的模型目录（支持 comm_{COMM} 下副本布局）。"""
    for rel in relative_candidates:
        p = os.path.normpath(rel)
        if os.path.isdir(p) and os.path.isfile(os.path.join(p, "config.json")):
            return p
    return None


def _is_valid_hf_model_dir(model_dir: str) -> bool:
    """仅在目录确实是可加载 HF CausalLM 模型时返回 True。"""
    if not model_dir or not os.path.isdir(model_dir):
        return False
    cfg = os.path.join(model_dir, "config.json")
    if not os.path.isfile(cfg):
        return False
    try:
        with open(cfg, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if not isinstance(obj, dict) or not obj.get("model_type"):
            return False
    except Exception:
        return False
    if os.path.isfile(os.path.join(model_dir, "model.safetensors")):
        return True
    if os.path.isfile(os.path.join(model_dir, "pytorch_model.bin")):
        return True
    if os.path.isfile(os.path.join(model_dir, "model.safetensors.index.json")):
        return True
    if glob.glob(os.path.join(model_dir, "model-*-of-*.safetensors")):
        return True
    return False


def _filter_uids_by_rewrite_ok(uid_list, rewrite_ok: set) -> list:
    """只保留「本轮 LLM 重写成功」的 uid；失败但回退原文者不参与 DPO 池。"""
    if not uid_list:
        return []
    out = []
    for u in uid_list:
        try:
            if int(u) in rewrite_ok:
                out.append(u)
        except (TypeError, ValueError):
            if u in rewrite_ok:
                out.append(u)
    return out


def _build_dpo_symbolic_global_stats(
    epoch: int,
    pipeline_cfg: dict,
    lam_symbolic: float,
    n_debate_uids: int,
) -> str:
    """
    供 DPO 子进程内 run_symbolic_for_dpo_candidate：注入 [DPO_GLOBAL_STATS]。
    须明确：优化主体仍是 DPO（在检测器 score 上构造偏好对）；符号化仅辅助小权重的排序修正，不得压过主信号。
    """
    pl = pipeline_cfg or {}
    lines = [
        "[DPO_SYMBOLIC_GLOBAL]",
        f"epoch={int(epoch)}",
        f"dpo_lambda_symbolic={float(lam_symbolic):.4f}（刻意取小，使符号化仅作辅票/微调；主信号恒为检测器 p_det）",
        "角色说明：DPO/检测器是优化主体；符号化（symbolic_score）仅为候选池里「一票」——"
        "final_score = min(1.0, p_det + lambda * symbolic_score)，λ 小则符号项不可喧宾夺主。",
        "若需在符号化中强调拟真，应以「不过度压过 p_det 排序结果」为底线；勿把符号化当唯一目标。",
        f"本 epoch 门控辩论可注入 uid 数≈{int(n_debate_uids)}（作论据参考，非 DPO 主损失）。",
        f"detector_human_class_index={pl.get('detector_human_class_index', 0)}",
    ]
    if bool(pl.get("dpo_symbolic_in_preference", False)):
        lines.append(
            "dpo_symbolic_in_preference=true：在检测器主序上叠一小项 λ·symbolic，排序仍以 p_det 为主导。"
        )
    return "\n".join(lines)


def _dpo_sample_weight_context_for_symbolic(
    uid,
    p_human: float,
    lam: float,
) -> str:
    """
    单条 DPO 候选：主权重仍是 p_det；符号分仅作小修正。供符号化侧参考，避免提示模型「符号化可主导排序」。
    """
    return "\n".join(
        [
            "[SAMPLE_DPO_WEIGHT]",
            f"dpo_target_uid={uid}",
            f"主信号（检测器，DPO 主体依据）: BotRGCN P(human)={float(p_human):.6f}",
            f"辅项系数 lambda_symbolic={float(lam):.6f}（应远小于 1；仅微调，不可盖过 p_det）",
            "门控/辩论见 debate_record，仅供拟真改写的论据参考。",
            "symbolic_score 为辅助分：高表示在不大改 p_det 排序前提下略利于拟人表达；DPO 仍以对检测器序列为核心的偏好对为主。",
        ]
    )


def _hydrate_human_data_from_flat_backup(comm: int, proc_folder: str, required_names: tuple) -> None:
    """当 human_data/*.pt 缺失时，从 data/processed_data_backup_comm{N} 等扁平目录复制同名文件。"""
    hd = os.path.join(proc_folder, "human_data")
    missing = [n for n in required_names if not os.path.isfile(os.path.join(hd, n))]
    if not missing:
        return
    flat_roots = [
        os.path.normpath(f"./data/processed_data_backup_comm{comm}"),
        os.path.normpath(f"./data/processed_data_backup/community_{comm}"),
    ]
    for root in flat_roots:
        if not os.path.isdir(root) or not os.path.isfile(os.path.join(root, "tweets_tensor.pt")):
            continue
        os.makedirs(hd, exist_ok=True)
        for n in missing:
            src, dst = os.path.join(root, n), os.path.join(hd, n)
            if os.path.isfile(src) and not os.path.isfile(dst):
                shutil.copy2(src, dst)
        print(f"[train] 已从扁平备份同步 human_data: {root} -> {hd}", flush=True)
        return


tweets_df = None
all_tweets = None
users_df = None
labels_df = None
user_ids = None
uid_index = None
bot_ids = None
bot_indices = None
human_ids = None
indexed_human_ids = None
DPO_config = None
peft_config = None
feature_extract = None
dpo_dataset_size = None
batch_size = None
training_epoch = None
dataset = None
bot_dataset = None
inputs = None
model_path = None
dpo_dataset_path = "./data/dpo_data"
model_discriminator = None
optimizer_discriminator = None
loss_func_discriminator = None


def _init_training_runtime():
    """
    仅在主进程执行一次重型初始化。
    关键目标：避免 multiprocessing spawn 子进程重复加载 RoBERTa/图数据，拖慢 rewrite。
    """
    global tweets_df, all_tweets, users_df, labels_df, user_ids, uid_index
    global bot_ids, bot_indices, human_ids, indexed_human_ids
    global DPO_config, peft_config, feature_extract, dpo_dataset_size, batch_size, training_epoch
    global dataset, bot_dataset, inputs, model_path

    print(f"[init] start runtime init for community={COMM}", flush=True)
    _hydrate_human_data_from_flat_backup(COMM, processed_data_folder, _REQUIRED_HUMAN_PT)

    _tweet_json = raw_data_folder + "tweet.json"
    print(f"[init] loading tweets_df from {_tweet_json}", flush=True)
    tweets_df = pd.read_json(_tweet_json)
    print(f"[init] tweets_df loaded: rows={len(tweets_df)}", flush=True)

    _id_tweet_json = processed_data_folder + "id_tweet.json"
    print(f"[init] loading all_tweets from {_id_tweet_json}", flush=True)
    with open(_id_tweet_json, "r", encoding="utf-8") as f:
        all_tweets = json.load(f)
    print(f"[init] all_tweets loaded: users={len(all_tweets)}", flush=True)

    users_df = pd.read_json(raw_data_folder + "user_summary.json")
    labels_df = pd.read_csv(raw_data_folder + "label.csv")
    user_ids = labels_df["id"].values
    uid_index = {uid: index for index, uid in enumerate(user_ids)}
    bot_ids = labels_df[labels_df["label"] == "bot"]["id"].tolist()
    bot_indices = [uid_index[key] for key in bot_ids if key in uid_index]
    human_ids = labels_df[labels_df["label"] == "human"]["id"].tolist()
    indexed_human_ids = list(enumerate(human_ids))

    DPO_config = DPOConfig(**config["DPO_trainer"], bf16=False, fp16=True, gradient_checkpointing=True)
    peft_config = LoraConfig(**config["peft"])

    # 仅当 config.json 显式含 "seed" 时固定随机性；SALFEvo 等旧配置无该字段时保持原有非确定性行为
    if "seed" in config:
        _seed = int(config["seed"])
        import random as _random

        _random.seed(_seed)
        np.random.seed(_seed)
        torch.manual_seed(_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(_seed)
        print(f"[init] random seed={_seed} (config.seed)", flush=True)

    print(f"[init] building roberta feature extractor on {other_device}", flush=True)
    feature_extract = build_roberta_feature_extract(other_device)
    feature_extract.tokenizer.model_max_length = 512
    print("[init] roberta feature extractor ready", flush=True)

    dpo_dataset_size = config["DPO_dataset_size"]
    batch_size = config["generator_training"]["batch_size"]
    training_epoch = config["generator_training"]["epoch"]

    _human_data = os.path.join(processed_data_folder, "human_data")
    _missing_pt = [n for n in _REQUIRED_HUMAN_PT if not os.path.isfile(os.path.join(_human_data, n))]
    if _missing_pt:
        raise FileNotFoundError(
            f"社区 {COMM} 图数据未就绪，human_data 缺少: {_missing_pt}。"
            f"请先完成预处理生成上述 .pt 文件（当前期望目录: {_human_data}）。"
        )

    print(f"[init] building Twibot22 dataset from {processed_data_folder}", flush=True)
    dataset = Twibot22(root=processed_data_folder, device=other_device, process=False, save=False)
    bot_dataset = Twibot22(root=bot_processed_data, device=other_device, process=False, save=False)
    print("[init] Twibot22 dataset objects ready", flush=True)

    des_tensor, tweets_tensor, num_prop, category_prop, edge_index, edge_type, labels, train_idx, val_idx, test_idx = dataset.dataloader(
        tweets_path="tweets_tensor.pt"
    )
    print(
        f"[init] dataloader ready: des={tuple(des_tensor.shape)}, tweets={tuple(tweets_tensor.shape)}, "
        f"num={tuple(num_prop.shape)}, cat={tuple(category_prop.shape)}, edges={tuple(edge_index.shape)}",
        flush=True,
    )

    inputs = [des_tensor, tweets_tensor, num_prop, category_prop, edge_index, edge_type, labels, train_idx, val_idx, test_idx]
    _sft = _resolve_pretrained_dir(
        os.path.join("models", "SFT", f"sft_merged_ckp_{COMM}"),
        os.path.join(f"comm_{COMM}", "models", "SFT", f"sft_merged_ckp_{COMM}"),
    )
    if _sft is None:
        raise FileNotFoundError(
            f"找不到社区 {COMM} 的 SFT 合并模型（需含 config.json）。"
            f"已尝试: models/SFT/sft_merged_ckp_{COMM} 与 comm_{COMM}/models/SFT/sft_merged_ckp_{COMM}"
        )
    model_path = _sft
    print(f"[init] runtime init done, initial model_path={model_path}", flush=True)

def build_DPO_data(
    prompts,
    response_1,
    response_2,
    score_1,
    score_2,
    target_uids=None,
    *,
    human_class_index: int = 0,
    p_human_complement_of_class0: bool = False,
):
    """
    按 detector 的 P(human) 两候选比较：chosen = 高拟人、rejected = 低拟人（EvoBot 主干，不调 debate/symbolic）。
    默认与 train_discrim 一致：2 类时 index 0 = human。若你确认 index0 是 P(bot)，可在 config.pipeline
    设 detector_p_human_complement_of_class0=true，则 P(human)=1-P(class0)。

    写入 botrgcn_* / salf_weight 供分析；TRL 训练时只取 prompt/chosen/rejected。
    """
    s1 = F.softmax(score_1, dim=1)
    s2 = F.softmax(score_2, dim=1)
    ncls = s1.size(1)
    hi = int(human_class_index)
    if hi < 0 or hi >= ncls:
        hi = 0
    if p_human_complement_of_class0:
        if ncls != 2:
            raise ValueError("detector_p_human_complement_of_class0 仅支持 2 类输出")
        ph1 = 1.0 - s1[:, 0]
        ph2 = 1.0 - s2[:, 0]
    else:
        ph1 = s1[:, hi]
        ph2 = s2[:, hi]
    filtered_data = []
    for i, prompt in enumerate(prompts):
        p1 = float(ph1[i].item())
        p2 = float(ph2[i].item())
        if p1 >= p2:
            chosen, rejected = response_1[i], response_2[i]
            p_chosen, p_rej = p1, p2
        else:
            chosen, rejected = response_2[i], response_1[i]
            p_chosen, p_rej = p2, p1
        margin = float(p_chosen - p_rej)
        row = {
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected,
            "botrgcn_p_human": p_chosen,
            "botrgcn_p_human_rejected": p_rej,
            "dpo_chosen_p_human": p_chosen,
            "dpo_rejected_p_human": p_rej,
            "dpo_score_margin": margin,
            "botrgcn_confidence": abs(p_chosen - 0.5),
            "salf_weight": float(abs(p_chosen - p_rej)) + 1e-8,
        }
        if target_uids is not None and i < len(target_uids):
            row["dpo_target_uid"] = target_uids[i]
        filtered_data.append(row)
    return filtered_data


def _response_text_to_tweet_list(each_response, url_pattern1, url_pattern2):
    """与 rewrite_bot_tweet._process_new_text_evo_style 同源（辩论/符号化与判别打分共用）。"""
    r = _process_new_text_evo_style(each_response, url_pattern1, url_pattern2)
    return r if r else [""]


def _p_human_one_candidate(
    each_response: str,
    feature_extract_local,
    model_discriminator_local,
    des_tensor,
    tweets_tensor,
    num_prop,
    category_prop,
    edge_index,
    edge_type,
    bot_row_idx: int,
    other_device_str: str,
    url_pattern1,
    url_pattern2,
    human_class_index: int,
    p_human_complement_of_class0: bool,
):
    results = _response_text_to_tweet_list(
        each_response, url_pattern1, url_pattern2
    )
    if len(results) == 0 or (len(results) == 1 and not str(results[0]).strip()):
        total_each_person_tweets = torch.zeros(768, device=other_device_str)
    else:
        all_tweet_tensor = torch.tensor(
            feature_extract_local(
                results,
                padding=True,
                max_length=512,
                truncation=True,
                batch_size=len(results),
            )
        )
        total_word_tensor = torch.mean(all_tweet_tensor, dim=2)
        total_each_person_tweets = torch.mean(total_word_tensor, dim=0)
    tws = total_each_person_tweets.to(other_device_str)
    tt2 = tweets_tensor.detach().clone()
    if bot_row_idx < 0 or bot_row_idx >= tt2.shape[0]:
        raise IndexError("bot_row_idx 越界")
    tt2[bot_row_idx] = tws
    outv = model_discriminator_local(
        des_tensor, tt2, num_prop, category_prop, edge_index, edge_type
    )
    s = F.softmax(outv[bot_row_idx : bot_row_idx + 1], dim=1)
    ncls = s.size(1)
    hi = int(human_class_index)
    if hi < 0 or hi >= ncls:
        hi = 0
    if p_human_complement_of_class0 and ncls == 2:
        return float((1.0 - s[0, 0]).item())
    return float(s[0, hi].item())


def _build_dpo_one_symbolic(
    prompt: str,
    pool_meta: list,
    det_only_winner: int,
    final_winner: int,
    final_loser: int,
    dpo_target_uid,
    pl: dict,
) -> dict:
    """
    pool_meta: 每项 {text, p_det, sym_score, final_score, is_rewrite, struct, original_text?}
    struct = run_symbolic_for_dpo_candidate 的返回（含 symbolic_rewrite_text 等）
    """
    w, l = final_winner, final_loser
    chosen_text = pool_meta[w]["text"]
    rejected_text = pool_meta[l]["text"]
    sym_w, sym_l = pool_meta[w]["struct"], pool_meta[l]["struct"]
    row = {
        "prompt": prompt,
        "chosen": chosen_text,
        "rejected": rejected_text,
        "botrgcn_p_human": float(pool_meta[w]["p_det"]),
        "botrgcn_p_human_rejected": float(pool_meta[l]["p_det"]),
        "dpo_chosen_p_human": float(pool_meta[w]["p_det"]),
        "dpo_rejected_p_human": float(pool_meta[l]["p_det"]),
        "detector_score_chosen": float(pool_meta[w]["p_det"]),
        "detector_score_rejected": float(pool_meta[l]["p_det"]),
        "symbolic_score_chosen": float(sym_w.get("symbolic_score", 0.0)),
        "symbolic_score_rejected": float(sym_l.get("symbolic_score", 0.0)),
        "symbolic_source_chosen": str(sym_w.get("source", "unknown")),
        "symbolic_source_rejected": str(sym_l.get("source", "unknown")),
        "parse_failed_symbolic_chosen": bool(sym_w.get("parse_failed", False)),
        "parse_failed_symbolic_rejected": bool(sym_l.get("parse_failed", False)),
        "final_score_chosen": float(pool_meta[w]["final_score"]),
        "final_score_rejected": float(pool_meta[l]["final_score"]),
        "original_candidate_text_chosen": str(pool_meta[w].get("original_text", pool_meta[w]["text"])),
        "original_candidate_text_rejected": str(pool_meta[l].get("original_text", pool_meta[l]["text"])),
        "symbolic_rewrite_text_chosen": str(sym_w.get("symbolic_rewrite_text", "")),
        "symbolic_rewrite_text_rejected": str(sym_l.get("symbolic_rewrite_text", "")),
        "symbolic_rationale_chosen": str(sym_w.get("symbolic_rationale", ""))[:8000],
        "symbolic_rationale_rejected": str(sym_l.get("symbolic_rationale", ""))[:8000],
        "dpo_score_margin": float(
            pool_meta[w]["final_score"] - pool_meta[l]["final_score"]
        ),
        "botrgcn_confidence": abs(float(pool_meta[w]["p_det"]) - 0.5),
        "salf_weight": float(
            abs(pool_meta[w]["final_score"] - pool_meta[l]["final_score"]) + 1e-8
        ),
        "whether_symbolic_changed_ranking": bool(det_only_winner != final_winner),
        "whether_rewrite_entered_chosen": bool(
            pool_meta[w].get("is_rewrite", False)
        ),
        "dpo_preference_score_mode": "detector+lambda*symbolic",
    }
    if dpo_target_uid is not None:
        row["dpo_target_uid"] = dpo_target_uid
    return row


def test_generate_data(batch_prompt, model_path, device):
    model_args = {
        # "torch_dtype": PRECISION_MAPPING[config["llm_model"]["precision_bits"]],
        "torch_dtype": torch.float16,
        "device_map": {"": device}
    }
    model_generator = Generator(model_path, **model_args)
    model_generator.model = get_peft_model(model_generator.model, peft_config)
    batch_response_1 = model_generator.generate_text(batch_prompt, max_length=1024, temperature=0.7, do_sample=True, repetition_penalty=1.3)
    processed_outputs = []
    for output in batch_response_1:
        response_output = re.sub(r'\[INST\].*?\[/INST\]', '', output, flags=re.DOTALL).strip()
        processed_outputs.append(response_output)
    print(f"=== prompt ===\n{batch_prompt}\n")
    print(f"=== response ===\n{processed_outputs}")


def _resolve_roberta_local_dir():
    """优先使用本地目录；不存在则返回 roberta-base（用于缓存/Hub）。"""
    env_p = os.environ.get("ROBERTA_MODEL_PATH", "").strip()
    candidates = []
    if env_p:
        candidates.append(os.path.abspath(env_p))
    candidates.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "roberta-base"))
    for d in candidates:
        if os.path.isfile(os.path.join(d, "config.json")):
            return d
    return "roberta-base"


def _vanilla_rewrite_lm_ref() -> str:
    """若 `models/pretrained/Llama-2-7b-chat-hf` 存在且含 config.json 则用该本地路径，否则用 Hub id。"""
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "pretrained", "Llama-2-7b-chat-hf")
    if os.path.isfile(os.path.join(p, "config.json")):
        return os.path.abspath(p)
    return "NousResearch/Llama-2-7b-chat-hf"


def build_roberta_feature_extract(device):
    """
    RoBERTa 特征 pipeline。

    默认从 Hugging Face 官方 Hub 拉取 ``roberta-base``。可用 ``ROBERTA_HUB_ID`` 覆盖仓库名。

    仅当 ``EVOBOT_ROBERTA_OFFLINE_FIRST=1`` 时，才先尝试本地目录（``ROBERTA_MODEL_PATH`` / ``models/roberta-base``）。
    远程失败且存在完整本地目录时，可设 ``EVOBOT_ROBERTA_LOCAL_FALLBACK=1``（默认 1）再尝试离线加载。
    """
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")

    hub_id = (os.environ.get("ROBERTA_HUB_ID", "") or "roberta-base").strip()
    local_dir = _resolve_roberta_local_dir()
    local_fallback = os.environ.get("EVOBOT_ROBERTA_LOCAL_FALLBACK", "1").strip().lower() in ("1", "true", "yes")

    def _build(model_ref: str, local_only: bool):
        tokenizer = AutoTokenizer.from_pretrained(model_ref, local_files_only=local_only)
        model = AutoModel.from_pretrained(model_ref, local_files_only=local_only)
        fe = pipeline(
            "feature-extraction",
            model=model,
            tokenizer=tokenizer,
            device=device,
            truncation=True,
            padding="max_length",
            add_special_tokens=True,
            max_length=512,
        )
        fe.tokenizer.model_max_length = 512
        return fe

    if local_dir != "roberta-base":
        try:
            fe = _build(local_dir, local_only=True)
            print(f"[train] RoBERTa 使用本地目录: {local_dir}", flush=True)
            return fe
        except Exception as e:
            print(f"[train] RoBERTa 本地加载失败，将尝试远程 Hub: {e}", flush=True)

    try:
        fe = _build(hub_id, local_only=False)
        print(
            f"[train] RoBERTa 远程加载成功: hub_id={hub_id}, HF_ENDPOINT={os.environ.get('HF_ENDPOINT', '')}",
            flush=True,
        )
        return fe
    except Exception as e:
        if local_fallback and local_dir != "roberta-base":
            print(f"[train] RoBERTa 远程加载失败，尝试本地目录: {e}", flush=True)
            fe = _build(local_dir, local_only=True)
            print(f"[train] RoBERTa 本地回退加载成功: {local_dir}", flush=True)
            return fe
        raise

def generate_data(gpu_id, queue, samples, model_path, inputs_dict, config_dict, comm):
    """
    在多进程环境中生成 DPO 数据
    所有需要的变量都通过参数传递，避免全局变量访问问题
    """
    import pandas as pd
    import json
    
    torch.cuda.set_device(gpu_id)
    device = f"cuda:{gpu_id}"
    other_device_str = config_dict["other_device"]
    
    # 重新加载配置和模型（子进程中无法访问父进程的全局变量）
    with open("./config.json", "r") as config_file:
        local_config = json.load(config_file)

    local_peft_config = LoraConfig(**local_config["peft"])
    PRECISION_MAPPING_LOCAL = {16: torch.float16, 32: torch.float32, 64: torch.float64}
    
    # 重新加载数据
    raw_data_folder_local = f"./data/raw_data/community_{comm}/"
    labels_df_local = pd.read_csv(raw_data_folder_local + "label.csv")
    bot_ids_local = labels_df_local[labels_df_local['label'] == 'bot']['id'].tolist()
    user_ids_local = labels_df_local['id'].values
    uid_index_local = {uid: index for index, uid in enumerate(user_ids_local)}
    uid_alias_local = _build_uid_alias_index(uid_index_local)
    users_df_local = pd.read_json(raw_data_folder_local + "user_summary.json")
    
    # 重新加载模型
    model_args = {
        "torch_dtype": PRECISION_MAPPING_LOCAL[local_config["llm_model"]["precision_bits"]],
        "device_map": {"": device}
    }
    model_generator = Generator(model_path, **model_args)
    model_generator.model = get_peft_model(model_generator.model, local_peft_config)
    model_generator.model.eval()
    
    # 重新加载判别器模型（与主进程当轮训练后的权重一致）
    from models.discriminator import build_detector, detector_ckpt_candidates, detector_type_from_config
    model_discriminator_local = build_detector(local_config, device=other_device_str)
    det_ckpt = config_dict.get("detector_ckpt_path")
    if det_ckpt and os.path.isfile(det_ckpt):
        state = torch.load(det_ckpt, map_location=other_device_str, weights_only=True)
        model_discriminator_local.load_state_dict(state)
    elif config_dict.get("dpo_current_epoch", -1) >= 0:
        det_type = detector_type_from_config(local_config)
        prev_ep = int(config_dict.get("dpo_current_epoch", -1))
        for bn in detector_ckpt_candidates(comm, prev_ep, det_type):
            p = os.path.join(detector_folder, bn)
            if os.path.isfile(p):
                state = torch.load(p, map_location=other_device_str, weights_only=True)
                model_discriminator_local.load_state_dict(state)
                break
    model_discriminator_local.eval()
    
    # 重新加载 feature extractor
    feature_extract_local = build_roberta_feature_extract(other_device_str)
    
    # 从 inputs_dict 恢复 tensor（需要移动到正确的设备）
    des_tensor = inputs_dict["des_tensor"].to(other_device_str)
    tweets_tensor = inputs_dict["tweets_tensor"].to(other_device_str)
    num_prop = inputs_dict["num_prop"].to(other_device_str)
    category_prop = inputs_dict["category_prop"].to(other_device_str)
    edge_index = inputs_dict["edge_index"].to(other_device_str)
    edge_type = inputs_dict["edge_type"].to(other_device_str)
    
    url_pattern1 = re.compile(r'https?://\S+')
    url_pattern2 = re.compile(r'http?://\S+')
    dpo_dataset = []
    batch_size_local = local_config["generator_training"]["batch_size"]
    
    print(f"\n=== DEBUG: generate_data函数参数 (GPU {gpu_id}) ===")
    print(f"samples参数: {samples}")
    print(f"batch_size_local: {batch_size_local}")
    print(f"bot_ids_local数量: {len(bot_ids_local)}")
    print(f"==========================================\n")
    
    pl_pipe = local_config.get("pipeline") or {}
    pool_ids = config_dict.get("dpo_target_user_ids")
    if pool_ids is not None:
        pool = _resolve_pool_uids_for_dpo(pool_ids, uid_index_local)
        if len(pool) == 0:
            pids = list(pool_ids) if pool_ids else []
            lab_preview = list(uid_index_local.keys())[:8]
            print(
                f"[DPO] GPU{gpu_id} 警告: dpo_target_user_ids 解析后池为空（主进程 n={len(pids)}，"
                f"子进程 label 可解析为 0）。"
                f" 传入样例(前5)={pids[:5]!r}；label 键样例(前8)={lab_preview!r}。"
                f" 请检查社区 label.csv 与门控 uid 是否同一数据域。",
                flush=True,
            )
            if bool(pl_pipe.get("dpo_resolve_empty_target_pool_fallback_to_bots", False)) and len(
                bot_ids_local
            ) > 0:
                pool = [u for u in bot_ids_local if u in uid_index_local]
                print(
                    f"[DPO] GPU{gpu_id} 已启用 pipeline.dpo_resolve_empty_target_pool_fallback_to_bots，"
                    f"回退到标签 bot 池 n={len(pool)}",
                    flush=True,
                )
            if len(pool) == 0:
                queue.put([])
                return
    else:
        pool = bot_ids_local
        if len(pool) == 0:
            pool = bot_ids_local

    for _ in tqdm(range(samples), desc=f"GPU {gpu_id}"):
        sample_user_ids = random.sample(pool, min(batch_size_local, len(pool)))
        su_uids, su_bix = [], []
        unresolved_examples = []
        for u in sample_user_ids:
            c = _canon_uid_in_label_index(u, uid_index_local)
            if c is None:
                un = _norm_uid_key(u)
                c = uid_alias_local.get(un)
                if c is None:
                    ut = _twibot_numeric_uid_tail(un)
                    if ut:
                        c = uid_alias_local.get(ut) or uid_alias_local.get("u" + ut)
            if c is not None:
                su_uids.append(c)
                su_bix.append(int(uid_index_local[c]))
            else:
                unresolved_examples.append((u, type(u).__name__))
        if len(su_uids) < len(sample_user_ids):
            print(
                f"[DPO] GPU{gpu_id} 警告: {len(sample_user_ids) - len(su_uids)} 个 uid 经 _canon_uid_in_label_index 仍无法对齐，已忽略",
                flush=True,
            )
            if unresolved_examples:
                print(
                    f"[DPO] GPU{gpu_id} 未对齐样例: {[repr(x[0]) + ':' + x[1] for x in unresolved_examples[:3]]}",
                    flush=True,
                )
        if not su_uids:
            print(f"[DPO] GPU{gpu_id} 本 batch 无有效 uid，跳过", flush=True)
            continue
        sample_user_ids = su_uids
        sample_bot_indices = su_bix
        batch_prompt = []
        for bot_id in sample_user_ids:
            neighbor_ids = find_user_neighbors(raw_data_folder_local + "edge.csv", bot_id, 5)
            neighbor_infos = []
            for neighbor_id in neighbor_ids:
                try:
                    neighbor_infos.append(users_df_local[users_df_local['id'] == neighbor_id].iloc[0])
                except:
                    pass
            user_info = users_df_local[users_df_local['id'] == bot_id].iloc[0]
            prompt = llama_prompt(user_info, neighbor_infos)
            batch_prompt.append(prompt)
        with torch.no_grad():
            # 生成稳定性：优先使用 max_new_tokens，避免超长采样在 fp16 上出现概率分布 nan/inf。
            _gt = local_config.get("generator_training") or {}
            _dpo_ml = int(_gt.get("dpo_generate_max_length", 2048))
            _dpo_mnt = int(_gt.get("dpo_generate_max_new_tokens", min(512, max(64, _dpo_ml // 4))))
            _dpo_temp = float(_gt.get("dpo_generate_temperature", 0.8))
            _dpo_top_p = float(_gt.get("dpo_generate_top_p", 0.9))
            _dpo_top_k = int(_gt.get("dpo_generate_top_k", 50))
            _dpo_rep = float(_gt.get("dpo_generate_repetition_penalty", 1.2))
            batch_response_1 = model_generator.generate_text(
                batch_prompt,
                max_new_tokens=max(1, _dpo_mnt),
                temperature=max(0.05, _dpo_temp),
                top_p=min(max(_dpo_top_p, 0.1), 1.0),
                top_k=max(1, _dpo_top_k),
                do_sample=True,
                repetition_penalty=max(1.0, _dpo_rep),
            )
            batch_response_2 = model_generator.generate_text(
                batch_prompt,
                max_new_tokens=max(1, _dpo_mnt),
                temperature=max(0.05, _dpo_temp),
                top_p=min(max(_dpo_top_p, 0.1), 1.0),
                top_k=max(1, _dpo_top_k),
                do_sample=True,
                repetition_penalty=max(1.0, _dpo_rep),
            )
            plx = local_config.get("pipeline") or {}
            rule_rank = bool(plx.get("dpo_rule_rank_enabled", False))
            use_symbolic = bool(plx.get("dpo_symbolic_in_preference", False))
            if rule_rank:
                from utils.rule_based_rank import build_dpo_rule_rank_rows, compute_style_score

                style_ref = config_dict.get("human_style_reference") or {}
                lam_rule = float(
                    config_dict.get(
                        "dpo_lambda_rule",
                        plx.get("dpo_lambda_rule", 0.1),
                    )
                )
                hci = int(plx.get("detector_human_class_index", 0))
                comp0 = bool(plx.get("detector_p_human_complement_of_class0", False))
                human_scores_1, human_scores_2 = [], []
                style_scores_1, style_scores_2 = [], []
                for i in range(len(batch_prompt)):
                    bix = sample_bot_indices[i]
                    for resp, hs_list, ss_list in (
                        (batch_response_1[i], human_scores_1, style_scores_1),
                        (batch_response_2[i], human_scores_2, style_scores_2),
                    ):
                        try:
                            ph = _p_human_one_candidate(
                                resp,
                                feature_extract_local,
                                model_discriminator_local,
                                des_tensor,
                                tweets_tensor,
                                num_prop,
                                category_prop,
                                edge_index,
                                edge_type,
                                bix,
                                other_device_str,
                                url_pattern1,
                                url_pattern2,
                                hci,
                                comp0,
                            )
                        except Exception as e:
                            print(
                                f"[DPO][RuleRank] p_human 失败 GPU{gpu_id} i={i}: {e}",
                                flush=True,
                            )
                            ph = 0.0
                        hs_list.append(float(ph))
                        ss_list.append(float(compute_style_score(resp, style_ref)))
                try:
                    dpo_data = build_dpo_rule_rank_rows(
                        batch_prompt,
                        batch_response_1,
                        batch_response_2,
                        human_scores_1,
                        human_scores_2,
                        style_scores_1,
                        style_scores_2,
                        lambda_rule=lam_rule,
                        target_uids=sample_user_ids,
                    )
                    dpo_dataset.extend(dpo_data)
                except Exception as e:
                    print(f"Error building RuleRank DPO data on GPU {gpu_id}: {e}")
                    continue
            elif not use_symbolic:
                response_tensor = []
                for each_response in batch_response_1 + batch_response_2:
                    results = _process_new_text_evo_style(each_response, url_pattern1, url_pattern2)
                    if len(results) == 0:
                        total_each_person_tweets = torch.zeros(768)
                    else:
                        all_tweet_tensor = torch.tensor(
                            feature_extract_local(
                                results,
                                padding=True,
                                max_length=512,
                                truncation=True,
                                batch_size=len(results),
                            )
                        )
                        total_word_tensor = torch.mean(all_tweet_tensor, dim=2)
                        total_each_person_tweets = torch.mean(total_word_tensor, dim=0)
                    response_tensor.append(total_each_person_tweets)

                response_tensor = torch.cat(response_tensor, dim=0).to(other_device_str)
                tweets_tensor_1 = tweets_tensor.detach().clone()
                tweets_tensor_1[sample_bot_indices] = response_tensor[: len(sample_user_ids)]
                tweets_tensor_2 = tweets_tensor.detach().clone()
                tweets_tensor_2[sample_bot_indices] = response_tensor[len(sample_user_ids) :]
                output_1 = model_discriminator_local(
                    des_tensor, tweets_tensor_1, num_prop, category_prop, edge_index, edge_type
                )
                output_2 = model_discriminator_local(
                    des_tensor, tweets_tensor_2, num_prop, category_prop, edge_index, edge_type
                )
                response_score_1 = output_1[sample_bot_indices]
                response_score_2 = output_2[sample_bot_indices]
                try:
                    pl = local_config.get("pipeline") or {}
                    hci = int(pl.get("detector_human_class_index", 0))
                    comp0 = bool(pl.get("detector_p_human_complement_of_class0", False))
                    dpo_data = build_DPO_data(
                        batch_prompt,
                        batch_response_1,
                        batch_response_2,
                        response_score_1,
                        response_score_2,
                        target_uids=sample_user_ids,
                        human_class_index=hci,
                        p_human_complement_of_class0=comp0,
                    )
                    dpo_dataset.extend(dpo_data)
                except Exception as e:
                    print(f"Error building DPO data on GPU {gpu_id}: {e}")
                    continue
            else:
                from utils.symbolic_dpo_assist import run_symbolic_for_dpo_candidate

                sym_cfg = local_config.get("salf_symbolic") or {}
                add_rw = bool(plx.get("dpo_symbolic_add_rewrite_to_pool", True))
                hci = int(plx.get("detector_human_class_index", 0))
                comp0 = bool(plx.get("detector_p_human_complement_of_class0", False))
                dpo_ep = int(config_dict.get("dpo_current_epoch", -1))
                for i in range(len(batch_prompt)):
                    pr = batch_prompt[i]
                    uid = sample_user_ids[i] if i < len(sample_user_ids) else None
                    bix = sample_bot_indices[i]
                    r1, r2 = batch_response_1[i], batch_response_2[i]
                    try:
                        p1 = _p_human_one_candidate(
                            r1,
                            feature_extract_local,
                            model_discriminator_local,
                            des_tensor,
                            tweets_tensor,
                            num_prop,
                            category_prop,
                            edge_index,
                            edge_type,
                            bix,
                            other_device_str,
                            url_pattern1,
                            url_pattern2,
                            hci,
                            comp0,
                        )
                        p2 = _p_human_one_candidate(
                            r2,
                            feature_extract_local,
                            model_discriminator_local,
                            des_tensor,
                            tweets_tensor,
                            num_prop,
                            category_prop,
                            edge_index,
                            edge_type,
                            bix,
                            other_device_str,
                            url_pattern1,
                            url_pattern2,
                            hci,
                            comp0,
                        )
                    except Exception as e:
                        print(
                            f"[DPO] p_human 计算失败 uid={uid} (GPU{gpu_id}) bix={bix} "
                            f"tweets_n={tweets_tensor.shape[0]}: {e}",
                            flush=True,
                        )
                        traceback.print_exc()
                        continue
                    deb_map = config_dict.get("debate_records_by_uid") or {}
                    deb_rec = _lookup_debate_for_uid(deb_map, uid)
                    if not isinstance(deb_rec, dict):
                        deb_rec = {}
                    gstats = str(config_dict.get("dpo_symbolic_global_stats") or "")
                    lam = float(
                        config_dict.get(
                            "dpo_lambda_symbolic",
                            plx.get("dpo_lambda_symbolic", 0.1),
                        )
                    )
                    try:
                        # API 符号化路径下两候选独立，可并发降低单样本等待时长。
                        sym_mode = str((sym_cfg or {}).get("mode", "api")).strip().lower()
                        sym_workers = int((sym_cfg or {}).get("api_concurrency_per_sample", 2))
                        sym_workers = max(1, min(sym_workers, 2))
                        if sym_mode == "api" and sym_workers > 1:
                            with ThreadPoolExecutor(max_workers=2) as ex:
                                f1 = ex.submit(
                                    run_symbolic_for_dpo_candidate,
                                    r1,
                                    sym_cfg,
                                    current_prompt=pr,
                                    debate_record=deb_rec,
                                    global_stats=gstats,
                                    sample_weight_context=_dpo_sample_weight_context_for_symbolic(
                                        uid, p1, lam
                                    ),
                                )
                                f2 = ex.submit(
                                    run_symbolic_for_dpo_candidate,
                                    r2,
                                    sym_cfg,
                                    current_prompt=pr,
                                    debate_record=deb_rec,
                                    global_stats=gstats,
                                    sample_weight_context=_dpo_sample_weight_context_for_symbolic(
                                        uid, p2, lam
                                    ),
                                )
                                s1 = f1.result()
                                s2 = f2.result()
                        else:
                            s1 = run_symbolic_for_dpo_candidate(
                                r1,
                                sym_cfg,
                                current_prompt=pr,
                                debate_record=deb_rec,
                                global_stats=gstats,
                                sample_weight_context=_dpo_sample_weight_context_for_symbolic(
                                    uid, p1, lam
                                ),
                            )
                            s2 = run_symbolic_for_dpo_candidate(
                                r2,
                                sym_cfg,
                                current_prompt=pr,
                                debate_record=deb_rec,
                                global_stats=gstats,
                                sample_weight_context=_dpo_sample_weight_context_for_symbolic(
                                    uid, p2, lam
                                ),
                            )
                    except Exception as e:
                        print(
                            f"[DPO] symbolic 辅助非静默失败 uid={uid} (GPU{gpu_id}): {e}",
                            flush=True,
                        )
                        s1 = {
                            "symbolic_score": 0.0,
                            "symbolic_rewrite_text": r1,
                            "symbolic_rationale": repr(e),
                            "parse_failed": True,
                            "source": "exception",
                        }
                        s2 = {
                            "symbolic_score": 0.0,
                            "symbolic_rewrite_text": r2,
                            "symbolic_rationale": repr(e),
                            "parse_failed": True,
                            "source": "exception",
                        }
                    try:
                        # 注意：这里是“候选文本池”，不能复用外层的 uid 采样池变量名 pool。
                        cand_pool = [
                            {
                                "text": r1,
                                "p_det": p1,
                                "struct": s1,
                                "is_rewrite": False,
                                "original_text": r1,
                            },
                            {
                                "text": r2,
                                "p_det": p2,
                                "struct": s2,
                                "is_rewrite": False,
                                "original_text": r2,
                            },
                        ]
                        if add_rw:
                            rw1 = (s1.get("symbolic_rewrite_text") or r1).strip()
                            rw2 = (s2.get("symbolic_rewrite_text") or r2).strip()
                            if rw1 and rw1 != r1.strip():
                                p1r = _p_human_one_candidate(
                                    rw1,
                                    feature_extract_local,
                                    model_discriminator_local,
                                    des_tensor,
                                    tweets_tensor,
                                    num_prop,
                                    category_prop,
                                    edge_index,
                                    edge_type,
                                    bix,
                                    other_device_str,
                                    url_pattern1,
                                    url_pattern2,
                                    hci,
                                    comp0,
                                )
                                cand_pool.append(
                                    {
                                        "text": rw1,
                                        "p_det": p1r,
                                        "struct": s1,
                                        "is_rewrite": True,
                                        "original_text": r1,
                                    }
                                )
                            if rw2 and rw2 != r2.strip():
                                p2r = _p_human_one_candidate(
                                    rw2,
                                    feature_extract_local,
                                    model_discriminator_local,
                                    des_tensor,
                                    tweets_tensor,
                                    num_prop,
                                    category_prop,
                                    edge_index,
                                    edge_type,
                                    bix,
                                    other_device_str,
                                    url_pattern1,
                                    url_pattern2,
                                    hci,
                                    comp0,
                                )
                                cand_pool.append(
                                    {
                                        "text": rw2,
                                        "p_det": p2r,
                                        "struct": s2,
                                        "is_rewrite": True,
                                        "original_text": r2,
                                    }
                                )
                        seen_txt = set()
                        pool2 = []
                        for it in cand_pool:
                            k = (it["text"] or "").strip()
                            if not k or k in seen_txt:
                                continue
                            seen_txt.add(k)
                            ssc = float(
                                (it.get("struct") or {}).get("symbolic_score", 0.0)
                            )
                            # p_det 为主项；λ 宜小，避免符号分压过检测器（DPO 仍以检测器序列为构建偏好对的核心）
                            fin = float(
                                min(1.0, float(it["p_det"]) + lam * ssc)
                            )
                            it2 = dict(it)
                            it2["final_score"] = fin
                            pool2.append(it2)
                        cand_pool = pool2
                        if len(cand_pool) < 2:
                            print(
                                f"[DPO] GPU{gpu_id} 候选池<2 条，跳过本 batch 索引 {i}。",
                                flush=True,
                            )
                            continue
                        det_only_w = max(
                            range(len(cand_pool)), key=lambda j: float(cand_pool[j]["p_det"])
                        )
                        # DPO: chosen/rejected 由 final 排序；按 (score, index) 排序后取首尾，避免分数全同时 max/min 都落到同一元素
                        idxs = list(range(len(cand_pool)))
                        order = sorted(
                            idxs,
                            key=lambda j: (float(cand_pool[j]["final_score"]), j),
                            reverse=True,
                        )
                        fr_w, fr_l = order[0], order[-1]
                        row = _build_dpo_one_symbolic(
                            pr,
                            cand_pool,
                            int(det_only_w),
                            int(fr_w),
                            int(fr_l),
                            uid,
                            plx,
                        )
                        # 风格实验 jsonl 行：每条原候选 + 对应改写
                        se = []
                        for otxt, sdict, ph_o in ((r1, s1, p1), (r2, s2, p2)):
                            rwt = (sdict.get("symbolic_rewrite_text") or otxt).strip()
                            if rwt == (otxt or "").strip() or not rwt:
                                ph_r = ph_o
                            else:
                                ph_r = _p_human_one_candidate(
                                    rwt,
                                    feature_extract_local,
                                    model_discriminator_local,
                                    des_tensor,
                                    tweets_tensor,
                                    num_prop,
                                    category_prop,
                                    edge_index,
                                    edge_type,
                                    bix,
                                    other_device_str,
                                    url_pattern1,
                                    url_pattern2,
                                    hci,
                                    comp0,
                                )
                            se.append(
                                {
                                    "uid": str(uid),
                                    "epoch": dpo_ep,
                                    "original_text": otxt,
                                    "symbolic_rewrite_text": rwt,
                                    "detector_score_original": float(ph_o),
                                    "detector_score_rewrite": float(ph_r),
                                    "symbolic_score": float(
                                        sdict.get("symbolic_score", 0.0)
                                    ),
                                    "rationale": (sdict.get("symbolic_rationale") or "")[
                                        :4000
                                    ],
                                    "parse_failed": bool(sdict.get("parse_failed", False)),
                                    "source": str(sdict.get("source", "unknown")),
                                }
                            )
                        row["_symbolic_style_eval"] = se
                        dpo_dataset.append(row)
                    except Exception as e:
                        print(
                            f"Error building DPO+symbolic data on GPU {gpu_id} i={i}: {e}",
                            flush=True,
                        )
                        continue
    
    # 样本已在 CPU 队列里。先丢掉本进程的 7B / 检测器，再交给父进程。
    try:
        del model_generator
        del model_discriminator_local
        del feature_extract_local
    except Exception:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if len(dpo_dataset) > 0:
        queue.put(dpo_dataset)
    else:
        print(f"Warning: GPU {gpu_id} generated 0 samples")
        queue.put([])

if __name__ == '__main__':
    _init_training_runtime()
    all_inputs = {"original bot": inputs.copy()}

    _auto_resume = _auto_resume_enabled(config)
    resume_ctx = None
    if _auto_resume:
        resume_ctx = _build_resume_context(
            COMM,
            training_epoch,
            config,
            processed_data_folder=processed_data_folder,
            dpo_dataset_path=dpo_dataset_path,
            detector_folder=detector_folder,
            detector_ckpt_name_fn=detector_ckpt_name,
            detector_type=detector_type_from_config(config),
            resolve_pretrained_dir_fn=_resolve_pretrained_dir,
            initial_sft_model_path=model_path,
        )
        print(
            _format_stage_status_table(
                COMM,
                training_epoch,
                config,
                processed_data_folder=processed_data_folder,
                dpo_dataset_path=dpo_dataset_path,
                detector_folder=detector_folder,
                detector_ckpt_name_fn=detector_ckpt_name,
                detector_type=detector_type_from_config(config),
                resolve_pretrained_dir_fn=_resolve_pretrained_dir,
            ),
            flush=True,
        )
        if resume_ctx.start_epoch >= training_epoch:
            print("[Resume] 全部 epoch 已完成，无需继续训练。", flush=True)
            sys.exit(0)
 
    detector_type = detector_type_from_config(config)
    model_discriminator = build_detector(config, device=other_device)
    optimizer_discriminator = torch.optim.AdamW(model_discriminator.parameters(),
                            lr=config["discriminator"]["lr"],weight_decay=config["discriminator"]["weight_decay"])
    loss_func_discriminator = nn.CrossEntropyLoss()
    '''Pretrain discriminator on raw data'''
    _skip_pretrain = bool(resume_ctx and resume_ctx.skip_detector_pretrain)
    if _skip_pretrain:
        print(
            f"\n[Resume] 跳过 raw 检测器预训练，加载 ep{resume_ctx.detector_load_epoch} checkpoint\n",
            flush=True,
        )
        _load_detector_checkpoint(
            model_discriminator,
            COMM,
            resume_ctx.detector_load_epoch,
            detector_folder,
            detector_ckpt_name,
            detector_type,
            other_device,
        )
    else:
        print("\n=== raw data detector ===\n")
        train_discrim(model=model_discriminator,
                    loss_func=loss_func_discriminator,
                    optimizer=optimizer_discriminator,
                    epochs=config["discriminator"]["pretrain_epochs"],
                    inputs=all_inputs)
        # torch.save(model_discriminator.state_dict(), detector_folder + f'origin_bot_dataset_comm_{COMM}.pth')
        test_discrim(model=model_discriminator,
                    loss_func=loss_func_discriminator,
                    inputs=all_inputs)
    
    '''======================'''
    '''train on vanilla llama'''
    replace_indexed_human_ids = random.sample(indexed_human_ids, 500)
    replaced_human_indices, replaced_human_ids = zip(*replace_indexed_human_ids)
    print("Vanilla LLM results")
    set_start_method('spawn', force=True) 
    free_gpus = _choose_rewrite_gpu_ids(get_free_gpus, generator_device)
    num_gpus = len(free_gpus)
    vanilla_tweet_path = processed_data_folder + "id_tweet_vanilla.json"
    vanilla_tweets_tensor_path = processed_data_folder + "tweets_tensor_vanilla.pt"
    # 与主循环一致：默认不因「已有文件」跳过 Vanilla；续跑或 pipeline.reuse_vanilla=true 时复用旧产物
    _reuse_vanilla = bool((config.get("pipeline") or {}).get("reuse_vanilla", False))
    if resume_ctx and resume_ctx.skip_vanilla:
        _reuse_vanilla = True
    if not _reuse_vanilla:
        for _vp in (vanilla_tweet_path, vanilla_tweets_tensor_path):
            if os.path.isfile(_vp):
                os.remove(_vp)

    if _reuse_vanilla and os.path.isfile(vanilla_tweet_path):
        print("[train] pipeline.reuse_vanilla=true，跳过 Vanilla 多进程改写。", flush=True)
    else:
        bot_ids_per_gpu = len(bot_ids) // num_gpus if num_gpus > 0 else len(bot_ids) 
        manager = Manager()
        queue = manager.Queue()
        processes = []
        for i, gpu_id in enumerate(free_gpus):
            start_idx = i * bot_ids_per_gpu
            end_idx = start_idx + bot_ids_per_gpu
            if i != num_gpus - 1:
                bot_ids_gpu = bot_ids[start_idx:end_idx]
            else:
                bot_ids_gpu = bot_ids[start_idx:]
            _rewrite_backend = str((config.get("pipeline") or {}).get("bot_rewrite_backend", "local_llama")).strip().lower()
            if _rewrite_backend == "strong_api_ordinary":
                from utils.rewrite_bot_tweet import rewrite_all_bot_tweets_api

                _sym = config.get("salf_symbolic") or {}
                _deb = config.get("salf_debate") or {}
                _api_cfg = {
                    "api_base_url": _sym.get("api_base_url") or _deb.get("api_base_url") or "https://api.deepseek.com",
                    "api_model": _sym.get("api_model") or _deb.get("api_model") or "deepseek-chat",
                    "api_key_env": _sym.get("api_key_env") or _deb.get("api_key_env") or "DEEPSEEK_API_KEY",
                    "api_timeout_sec": float(_sym.get("api_timeout_sec") or _deb.get("api_timeout_sec") or 180),
                }
                p = Process(
                    target=rewrite_all_bot_tweets_api,
                    args=(gpu_id, bot_ids_gpu, COMM, queue, _api_cfg),
                )
            else:
                p = Process(target=rewrite_all_bot_tweets, args=(gpu_id, _vanilla_rewrite_lm_ref(), bot_ids_gpu, COMM, queue))
            processes.append(p)
            p.start()
        for p in processes:
            p.join()
        bad_exit = [p.pid for p in processes if p.exitcode not in (0, None)]
        if bad_exit:
            _shutdown_mp_manager(manager)
            raise RuntimeError(f"[Rewrite][Vanilla] 子进程异常退出: pids={bad_exit}")
        all_new_tweets = [None] * num_gpus
        rewrite_fail_stats = {}
        for _ in range(len(processes)):
            try:
                item = queue.get(timeout=7200)
            except Exception as e:
                _shutdown_mp_manager(manager)
                raise RuntimeError(f"[Rewrite][Vanilla] 等待子进程结果超时或队列异常: {e}") from e
            if isinstance(item, (list, tuple)) and len(item) == 3:
                gpu_id, responses, fail_stats = item
            else:
                gpu_id, responses = item
                fail_stats = {}
            if gpu_id not in free_gpus:
                print(f"[Rewrite][Vanilla] 忽略未知 gpu_id={gpu_id!r}，free_gpus={free_gpus}", flush=True)
                continue
            all_new_tweets[free_gpus.index(gpu_id)] = responses
            rewrite_fail_stats[gpu_id] = fail_stats if isinstance(fail_stats, dict) else {}
        _flat_v = []
        for block in all_new_tweets:
            if block is not None:
                _flat_v.extend(block)
        all_new_tweets = _flat_v
        print(f"\n===== REPLACED TWEET NUM: {len(all_new_tweets)}======\n")
        print(f"[Rewrite Stats][Vanilla] per_gpu_fail_reasons={rewrite_fail_stats}", flush=True)
        _shutdown_mp_manager(manager)

        replaced_tweet_dict = {}
        for tweet in all_new_tweets:
            if not isinstance(tweet, dict) or "text" not in tweet:
                continue
            k = _norm_uid_key(tweet.get("author_id"))
            if k:
                replaced_tweet_dict[k] = tweet["text"]
        replaced_tweets = []
        fallback_count = 0
        total_bot_count = 0
        for user_index in all_tweets:
            if int(user_index) in bot_indices:  # replaced bot
                total_bot_count += 1
                bot_id = user_ids[int(user_index)]
                bot_key = _norm_uid_key(bot_id)
                if bot_key in replaced_tweet_dict:
                    replaced_tweets.append({user_index: replaced_tweet_dict[bot_key]})
                else:
                    fallback_count += 1
                    replaced_tweets.append({user_index: all_tweets[user_index]})
            else:
                replaced_tweets.append({user_index: all_tweets[user_index]})
        print(
            f"[Rewrite Stats][Vanilla] bot_total={total_bot_count}, rewritten={total_bot_count - fallback_count}, "
            f"fallback_original={fallback_count}, fallback_rate={(fallback_count / total_bot_count if total_bot_count else 0):.2%}",
            flush=True,
        )
        if _strict_pipeline_enabled() and fallback_count > 0 and not _allow_rewrite_fallback():
            raise RuntimeError(
                f"[Rewrite][Vanilla] strict_success=true 且 allow_rewrite_fallback=false，不允许 fallback_original。"
                f" 当前 fallback={fallback_count}/{total_bot_count}"
            )
        if fallback_count > 0:
            print(
                f"[Rewrite][Vanilla] 检测到 fallback_original={fallback_count}/{total_bot_count}，"
                f"{'继续训练（允许回退）' if _allow_rewrite_fallback() else '当前配置不允许回退'}。",
                flush=True,
            )
        id_replaced_tweets = {k: v for d in replaced_tweets for k, v in d.items()}
        with open(vanilla_tweet_path, "w", encoding="utf-8") as f:
            json.dump(id_replaced_tweets, f, indent=4, ensure_ascii=False)

    # process replaced tweet
    if _reuse_vanilla and os.path.isfile(vanilla_tweets_tensor_path):
        print("[train] pipeline.reuse_vanilla=true，跳过 tweets_tensor_vanilla 重算。", flush=True)
    else:
        if os.path.isfile(vanilla_tweets_tensor_path):
            os.remove(vanilla_tweets_tensor_path)
        tweets_embedding(each_user_tweets_path=vanilla_tweet_path,
                          output_path=vanilla_tweets_tensor_path,
                          community=COMM, device=other_device)
    updated_tweets_tensor=torch.load(vanilla_tweets_tensor_path, weights_only=True).to(other_device)
    inputs[1] = updated_tweets_tensor
    
    '''======================'''
    '''Start main training loop'''

    print("\n=== Start main training loop! ===\n")
    _loop_start_epoch = resume_ctx.start_epoch if resume_ctx else 0
    if resume_ctx:
        model_path = resume_ctx.initial_model_path
        if _loop_start_epoch > 0:
            _restore_all_inputs_for_epochs(
                all_inputs,
                inputs,
                COMM,
                _loop_start_epoch - 1,
                processed_data_folder,
                other_device,
            )
            _prev_tw = os.path.join(processed_data_folder, f"tweets_tensor_dpo_{_loop_start_epoch - 1}.pt")
            inputs[1] = torch.load(_prev_tw, map_location=other_device, weights_only=True).to(other_device)
        elif resume_ctx.detector_load_epoch == 0 and "detector" in (resume_ctx.completed_stages.get(0) or set()):
            _tw0 = os.path.join(processed_data_folder, "tweets_tensor_dpo_0.pt")
            if os.path.isfile(_tw0):
                inputs[1] = torch.load(_tw0, map_location=other_device, weights_only=True).to(other_device)
                all_inputs["DPO0 bot"] = inputs.copy()
    # epoch 0 起自 SFT 合并模型（沿用模块顶部 _resolve_pretrained_dir 结果，勿再写死 ./models/SFT/...）
    print(f"\n=== Main loop: epochs {_loop_start_epoch}..{training_epoch - 1}, initial generator: {model_path} ===\n")
    set_start_method('spawn', force=True) 
    free_gpus = _choose_rewrite_gpu_ids(get_free_gpus, generator_device)
    num_gpus = len(free_gpus)
    for epoch in range(_loop_start_epoch, training_epoch):
        print(f"=== epoch: {epoch} ===")
        _release_parent_cuda(f"epoch {epoch} 子进程加载 7B 之前")
        free_gpus = _retain_gpus_for_7b(_choose_rewrite_gpu_ids(get_free_gpus, generator_device))
        num_gpus = len(free_gpus)

        # 每轮重写前释放本地辩论/符号化缓存，避免双卡 24G 显存挤占
        try:
            from utils.salf_debate import clear_local_debate_qwen_cache
            from utils.salf_symbolic import clear_local_symbolic_cache

            clear_local_debate_qwen_cache()
            clear_local_symbolic_cache()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

        '''use the sft model or dpo model to rewrite the replaced human tweet'''
        dpo_replaced_tweet_path = processed_data_folder + f"id_tweet_dpo_{epoch}.json"
        updated_tweets_tensor_path = processed_data_folder + f"tweets_tensor_dpo_{epoch}.pt"
        rewrite_ok_bot_ids = set()
        n_rw_ok = 0
        n_rw_fail = 0

        if resume_ctx and resume_ctx.should_skip(epoch, "rewrite"):
            print(f"[Resume][Epoch {epoch}] 跳过 Rewrite（{dpo_replaced_tweet_path} 已存在）", flush=True)
        else:
            bot_ids_per_gpu = len(bot_ids) // num_gpus if num_gpus > 0 else len(bot_ids) 
            manager = Manager()
            queue = manager.Queue()
            processes = []
            for i, gpu_id in enumerate(free_gpus):
                start_idx = i * bot_ids_per_gpu
                end_idx = start_idx + bot_ids_per_gpu
                if i != num_gpus - 1:
                    bot_ids_gpu = bot_ids[start_idx:end_idx]
                else:
                    bot_ids_gpu = bot_ids[start_idx:]
                _rw_backend = str((config.get("pipeline") or {}).get("bot_rewrite_backend", "local_llama")).strip().lower()
                if _rw_backend == "strong_api_ordinary":
                    from utils.rewrite_bot_tweet import rewrite_all_bot_tweets_api

                    _sym = config.get("salf_symbolic") or {}
                    _deb = config.get("salf_debate") or {}
                    _api_cfg = {
                        "api_base_url": _sym.get("api_base_url") or _deb.get("api_base_url") or "https://api.deepseek.com",
                        "api_model": _sym.get("api_model") or _deb.get("api_model") or "deepseek-chat",
                        "api_key_env": _sym.get("api_key_env") or _deb.get("api_key_env") or "DEEPSEEK_API_KEY",
                        "api_timeout_sec": float(_sym.get("api_timeout_sec") or _deb.get("api_timeout_sec") or 180),
                    }
                    p = Process(
                        target=rewrite_all_bot_tweets_api,
                        args=(gpu_id, bot_ids_gpu, COMM, queue, _api_cfg),
                    )
                else:
                    p = Process(target=rewrite_all_bot_tweets, args=(gpu_id, model_path, bot_ids_gpu, COMM, queue))
                processes.append(p)
                p.start()
            for p in processes:
                p.join()
            bad_exit = [p.pid for p in processes if p.exitcode not in (0, None)]
            if bad_exit:
                _shutdown_mp_manager(manager)
                raise RuntimeError(f"[Rewrite][Epoch {epoch}] 子进程异常退出: pids={bad_exit}")
            all_new_tweets = [None] * num_gpus
            rewrite_fail_stats = {}
            for _ in range(len(processes)):
                try:
                    item = queue.get(timeout=7200)
                except Exception as e:
                    _shutdown_mp_manager(manager)
                    raise RuntimeError(f"[Rewrite][Epoch {epoch}] 等待子进程结果超时或队列异常: {e}") from e
                if isinstance(item, (list, tuple)) and len(item) == 3:
                    gpu_id, responses, fail_stats = item
                else:
                    gpu_id, responses = item
                    fail_stats = {}
                if gpu_id not in free_gpus:
                    print(f"[Rewrite][Epoch {epoch}] 忽略未知 gpu_id={gpu_id!r}，free_gpus={free_gpus}", flush=True)
                    continue
                all_new_tweets[free_gpus.index(gpu_id)] = responses
                rewrite_fail_stats[gpu_id] = fail_stats if isinstance(fail_stats, dict) else {}
            _flat = []
            for block in all_new_tweets:
                if block is not None:
                    _flat.extend(block)
            all_new_tweets = _flat
            print(f"[Rewrite Stats][Epoch {epoch}] per_gpu_fail_reasons={rewrite_fail_stats}", flush=True)
            _rewrite_exceptions = sum(
                int((st or {}).get("exception", 0)) for st in rewrite_fail_stats.values() if isinstance(st, dict)
            )
            if _rewrite_exceptions >= 10:
                _shutdown_mp_manager(manager)
                raise RuntimeError(
                    f"[Rewrite][Epoch {epoch}] {_rewrite_exceptions} 条因异常失败，拒绝用原文回退继续训练。"
                    f" per_gpu={rewrite_fail_stats}"
                )
            _shutdown_mp_manager(manager)

            replaced_tweet_dict = {}
            for tweet in all_new_tweets:
                if not isinstance(tweet, dict) or "text" not in tweet:
                    continue
                k = _norm_uid_key(tweet.get("author_id"))
                if k:
                    replaced_tweet_dict[k] = tweet["text"]
            replaced_tweets = []
            fallback_count = 0
            total_bot_count = 0
            for user_index in all_tweets:
                if int(user_index) in bot_indices:  # replaced bot
                    total_bot_count += 1
                    bot_id = user_ids[int(user_index)]
                    bot_key = _norm_uid_key(bot_id)
                    if bot_key in replaced_tweet_dict:
                        replaced_tweets.append({user_index: replaced_tweet_dict[bot_key]})
                    else:
                        print(f"Warning: Bot {bot_id} (user_index {user_index}) rewrite failed, using original tweets")
                        fallback_count += 1
                        replaced_tweets.append({user_index: all_tweets[user_index]})
                else:
                    replaced_tweets.append({user_index: all_tweets[user_index]})
            print(
                f"[Rewrite Stats][Epoch {epoch}] bot_total={total_bot_count}, rewritten={total_bot_count - fallback_count}, "
                f"fallback_original={fallback_count}, fallback_rate={(fallback_count / total_bot_count if total_bot_count else 0):.2%}",
                flush=True,
            )
            if _strict_pipeline_enabled() and fallback_count > 0 and not _allow_rewrite_fallback():
                raise RuntimeError(
                    f"[Rewrite][Epoch {epoch}] strict_success=true 且 allow_rewrite_fallback=false，不允许 fallback_original。"
                    f" 当前 fallback={fallback_count}/{total_bot_count}"
                )
            if fallback_count > 0:
                print(
                    f"[Rewrite][Epoch {epoch}] fallback_original={fallback_count}/{total_bot_count}，"
                    f"{'继续训练（允许回退）' if _allow_rewrite_fallback() else '当前配置不允许回退'}。",
                    flush=True,
                )

            for _ui in all_tweets:
                if int(_ui) not in bot_indices:
                    continue
                _bid = user_ids[int(_ui)]
                if _norm_uid_key(_bid) in replaced_tweet_dict:
                    try:
                        rewrite_ok_bot_ids.add(int(_bid))
                    except (TypeError, ValueError):
                        rewrite_ok_bot_ids.add(_bid)
            n_rw_ok = int(total_bot_count - fallback_count) if total_bot_count else 0
            n_rw_fail = int(fallback_count)
            print(
                f"[Rewrite→DPO][Epoch {epoch}] rewrite_success={n_rw_ok} rewrite_failed={n_rw_fail} "
                f"dpo_excluded_due_to_rewrite_fail={n_rw_fail}",
                flush=True,
            )

            id_replaced_tweets = {k: v for d in replaced_tweets for k, v in d.items()}
            with open(dpo_replaced_tweet_path, "w", encoding="utf-8") as f:
                json.dump(id_replaced_tweets, f, indent=4, ensure_ascii=False)
        
        '''update tweets tensor'''
        if resume_ctx and resume_ctx.should_skip(epoch, "tweets_tensor"):
            print(f"[Resume][Epoch {epoch}] 跳过 tweets embedding（{updated_tweets_tensor_path} 已存在）", flush=True)
        else:
            # preprocess.tweets_embedding 在输出已存在时会直接跳过，需先删除以实现覆盖
            if os.path.isfile(updated_tweets_tensor_path):
                os.remove(updated_tweets_tensor_path)
            tweets_embedding(each_user_tweets_path=dpo_replaced_tweet_path, 
                             output_path=updated_tweets_tensor_path,
                             community=COMM, dpo_epoch=epoch, device=other_device)
        updated_tweets_tensor=torch.load(updated_tweets_tensor_path, weights_only=True).to(other_device)
        inputs[1] = updated_tweets_tensor
        all_inputs[f"DPO{epoch} bot"] = inputs.copy()

        '''train detector'''
        os.makedirs(detector_folder, exist_ok=True)
        det_ckpt = os.path.join(detector_folder, detector_ckpt_name(COMM, epoch, detector_type))
        if resume_ctx and resume_ctx.should_skip(epoch, "detector"):
            print(f"\n[Resume][Epoch {epoch}] 跳过检测器训练，加载 {det_ckpt}\n", flush=True)
            _load_detector_checkpoint(
                model_discriminator,
                COMM,
                epoch,
                detector_folder,
                detector_ckpt_name,
                detector_type,
                other_device,
            )
        else:
            print(f"\n=== detector training: {epoch} ===\n")
            train_discrim(model=model_discriminator,
                    loss_func=loss_func_discriminator,
                    optimizer=optimizer_discriminator,
                    epochs=config["discriminator"]["pretrain_epochs"],
                    inputs=all_inputs)
            test_discrim(model=model_discriminator,
                        loss_func=loss_func_discriminator,
                        inputs=all_inputs)
            torch.save(model_discriminator.state_dict(), det_ckpt)

        # --- 辩论式（标准流程必开）：检测器全图人类排序 → SALF 二轮门控 → 拟机器人用户池，仅影响「谁进 DPO 池」；chosen/rejected 仍只由检测器。---
        pipe = config.get("pipeline") or {}
        debate_robot_uids: list = []
        debate_records_by_uid: dict = {}
        dpo_target_user_ids = None
        source_counter = {}
        parse_failed_count = 0
        gate_path = os.path.join(processed_data_folder, f"human_gate_{epoch}.json")

        if bool(pipe.get("enabled", True)):
            if resume_ctx and resume_ctx.should_skip(epoch, "debate"):
                print(f"[Resume][Epoch {epoch}] 跳过人类门控构建，加载 {gate_path}", flush=True)
                debate_robot_uids, debate_records_by_uid, gate_meta = _load_human_gate_artifact(gate_path)
                mode_tag = str(gate_meta.get("mode", "debate_robot_humans"))
                if mode_tag == "bottom_k_only" or len(debate_robot_uids) >= int(
                    pipe.get("min_debate_robots_for_dpo", 4)
                ):
                    dpo_target_user_ids = list(debate_robot_uids)
                elif bool(pipe.get("fallback_to_label_bots", True)):
                    dpo_target_user_ids = None
                    mode_tag = "fallback_label_bots"
                else:
                    dpo_target_user_ids = list(debate_robot_uids)
                source_counter = dict(gate_meta.get("debate_source_counter") or {})
                parse_failed_count = int(gate_meta.get("parse_failed_count") or 0)
                pool_label = "Bottom-K" if mode_tag == "bottom_k_only" else "辩论拟机"
                print(
                    f"[pipeline] （续跑）DPO采样池={mode_tag}，{pool_label}={len(debate_robot_uids)}",
                    flush=True,
                )
            else:
                from utils.human_gate import (
                    human_node_indices,
                    rank_humans_by_detector_p_human,
                    debate_filter_humans,
                    save_human_gate_artifact,
                )

                # 标签张量始终位于 inputs[6]；避免作用域漂移导致 labels 未定义
                hi = human_node_indices(inputs[6].to(other_device))
                ranked_idx = rank_humans_by_detector_p_human(
                    model_discriminator,
                    [inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5]],
                    hi,
                )
                top_rank = int(pipe.get("human_detector_rank_top", 300))
                max_debate = int(pipe.get("human_debate_max_calls", 100))
                cand_idx = ranked_idx[: min(top_rank, len(ranked_idx))]
                candidate_uids = [user_ids[j] for j in cand_idx]

                debate_cfg = dict(config.get("salf_debate") or {})
                debate_cfg.setdefault("mode", "api")
                debate_cfg.setdefault("strict_debate", True)
                debate_cfg.setdefault("fallback_to_local", False)
                debate_cfg.setdefault("debate_device", "auto")
                debate_cfg.setdefault("llm_model", "deepseek-chat")
                debate_cfg.setdefault("remote_model", debate_cfg.get("llm_model"))
                debate_cfg.setdefault("local_model", "Qwen/Qwen2.5-3B-Instruct")
                debate_cfg.setdefault("api_base_url", "https://api.deepseek.com")
                debate_cfg.setdefault("api_model", "deepseek-chat")
                debate_cfg.setdefault("api_key_env", "DEEPSEEK_API_KEY")
                debate_cfg.setdefault("api_timeout_sec", 120)
                if str(debate_cfg.get("debate_device", "auto")).lower() == "auto":
                    debate_cfg["debate_device"] = config.get("gpu", {}).get("debate_device", "auto")

                gate_mode = str(pipe.get("human_gate_mode", "debate")).strip().lower()
                min_dr = int(pipe.get("min_debate_robots_for_dpo", 4))
                if gate_mode == "single_llm_judge":
                    # 同一底层 API 模型的一次直接评判，替换多角色多轮辩论。下游 symbolic / DPO / SFT 不在这里改。
                    debate_cfg["mode"] = "api"
                    debate_cfg["strict_debate"] = True
                    debate_cfg["fallback_to_local"] = False
                    from utils.salf_debate import reset_api_usage

                    reset_api_usage()
                    print(
                        "[pipeline] human_gate_mode=single_llm_judge："
                        "salf_debate.mode 强制为 api（单法官 JSON），strict_debate=True，禁止本地 fallback。",
                        flush=True,
                    )

                if gate_mode == "bottom_k_only":
                    pool_m = _resolve_bottom_k_pool_size(pipe, epoch)
                    pool_m = max(1, min(pool_m, len(candidate_uids)))
                    debate_robot_uids = list(candidate_uids[:pool_m])
                    debate_records_by_uid = {}
                    source_counter = {}
                    parse_failed_count = 0
                    if len(debate_robot_uids) >= min_dr:
                        dpo_target_user_ids = list(debate_robot_uids)
                        mode_tag = "bottom_k_only"
                    elif bool(pipe.get("fallback_to_label_bots", True)):
                        dpo_target_user_ids = None
                        mode_tag = "fallback_label_bots"
                        if _strict_pipeline_enabled():
                            raise RuntimeError(
                                f"[Bottom-K][Epoch {epoch}] strict_success=true，Bottom-K 池不足。"
                                f" 需要>={min_dr}，实际={len(debate_robot_uids)}（目标 M={pool_m}）。"
                            )
                    else:
                        dpo_target_user_ids = list(debate_robot_uids)
                        mode_tag = "bottom_k_only_partial"
                    save_human_gate_artifact(
                        gate_path,
                        debate_robot_uids,
                        debate_records_by_uid,
                        meta={
                            "mode": mode_tag,
                            "human_gate_mode": "bottom_k_only",
                            "candidates": len(candidate_uids),
                            "bottom_k_pool_size": pool_m,
                            "debate_source_counter": source_counter,
                            "parse_failed_count": parse_failed_count,
                        },
                    )
                    print(
                        f"[pipeline] Bottom-K Only：候选={len(candidate_uids)}，"
                        f"取最低 p_human 的 M={pool_m}，实际池={len(debate_robot_uids)}，"
                        f"DPO采样池={mode_tag}",
                        flush=True,
                    )
                elif gate_mode == "label_bots":
                    debate_robot_uids = []
                    debate_records_by_uid = {}
                    source_counter = {}
                    parse_failed_count = 0
                    dpo_target_user_ids = None
                    mode_tag = "label_bots"
                    save_human_gate_artifact(
                        gate_path,
                        debate_robot_uids,
                        debate_records_by_uid,
                        meta={
                            "mode": mode_tag,
                            "human_gate_mode": "label_bots",
                            "candidates": len(candidate_uids),
                            "note": "不跑辩论或单法官；DPO 使用标签 bot 池，偏好由检测器分数构造。",
                        },
                    )
                    print(
                        f"[pipeline] label_bots：跳过人类门控，DPO 使用标签 bot 池。"
                        f" 检测器人类候选仅记录数量={len(candidate_uids)}",
                        flush=True,
                    )
                else:
                    def _tweet_text_for_uid(uid):
                        j = uid_index.get(uid)
                        if j is None:
                            return ""
                        key = str(int(j))
                        tw = all_tweets.get(key)
                        if tw is None:
                            return ""
                        if isinstance(tw, list):
                            return " ".join(str(x) for x in tw if x)[:4000]
                        return str(tw)[:4000]

                    debate_robot_uids, debate_records_by_uid = debate_filter_humans(
                        candidate_uids, uid_index, _tweet_text_for_uid, debate_cfg, max_debate
                    )

                    source_counter = {}
                    full_salf_count = 0
                    fallback_count = 0
                    parse_failed_count = 0
                    for rec in debate_records_by_uid.values():
                        if not isinstance(rec, dict):
                            source = "unknown"
                            source_counter[source] = source_counter.get(source, 0) + 1
                            continue
                        meta = rec.get("debate_meta", {})
                        if not isinstance(meta, dict):
                            meta = {}
                        source = str(meta.get("source", rec.get("mode", "unknown")))
                        source_counter[source] = source_counter.get(source, 0) + 1
                        if bool(meta.get("is_full_salf_debate", False)):
                            full_salf_count += 1
                        if bool(meta.get("is_fallback", False)):
                            fallback_count += 1
                        parse_failed = bool(meta.get("parse_failed", False) or rec.get("parse_failed", False))
                        if not parse_failed and isinstance(rec.get("judge_result"), dict):
                            parse_failed = bool(rec["judge_result"].get("parse_failed", False))
                        if parse_failed:
                            parse_failed_count += 1
                    judged = len(debate_records_by_uid)
                    attempted = min(max_debate, len(candidate_uids))
                    skipped_gate = attempted - judged
                    print(
                        f"[Debate Source Stats][Epoch {epoch}] source_counter={source_counter}, "
                        f"full_salf={full_salf_count}, fallback={fallback_count}, parse_failed={parse_failed_count}, "
                        f"attempted={attempted}, judged={judged}, skipped_or_failed={skipped_gate}",
                        flush=True,
                    )
                    if len(debate_robot_uids) >= min_dr:
                        dpo_target_user_ids = list(debate_robot_uids)
                        mode_tag = "debate_robot_humans"
                    elif bool(pipe.get("fallback_to_label_bots", True)):
                        dpo_target_user_ids = None
                        mode_tag = "fallback_label_bots"
                        if _strict_pipeline_enabled():
                            raise RuntimeError(
                                f"[Debate][Epoch {epoch}] strict_success=true，辩论判拟机数量不足。"
                                f" 需要>={min_dr}，实际={len(debate_robot_uids)}。"
                            )
                    else:
                        dpo_target_user_ids = list(debate_robot_uids)
                        mode_tag = "debate_only_partial"

                    save_human_gate_artifact(
                        gate_path,
                        debate_robot_uids,
                        debate_records_by_uid,
                        meta={
                            "mode": mode_tag,
                            "human_gate_mode": gate_mode,
                            "candidates": len(candidate_uids),
                            "debate_source_counter": source_counter,
                            "full_salf_count": full_salf_count,
                            "fallback_count": fallback_count,
                            "parse_failed_count": parse_failed_count,
                        },
                    )
                    if gate_mode == "single_llm_judge":
                        from utils.salf_debate import get_api_usage

                        usage = get_api_usage()
                        print(
                            f"[SingleLLMJudge][Epoch {epoch}] api_requests={usage['requests']} "
                            f"prompt_tokens={usage['prompt_tokens']} "
                            f"completion_tokens={usage['completion_tokens']} "
                            f"entered_dpo_pool={len(debate_robot_uids)} "
                            f"parse_failed={parse_failed_count} fallback={fallback_count}",
                            flush=True,
                        )
                    print(
                        f"[pipeline] 检测器排序人类候选={len(candidate_uids)}，"
                        f"门控={gate_mode}，判拟机={len(debate_robot_uids)}，"
                        f"DPO采样池={mode_tag}",
                        flush=True,
                    )
                    try:
                        from utils.salf_debate import clear_local_debate_qwen_cache
                        from utils.salf_symbolic import clear_local_symbolic_cache

                        clear_local_debate_qwen_cache()
                        clear_local_symbolic_cache()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        print(
                            "[pipeline] 已释放本地 Qwen 辩论缓存，减轻显存占用（便于多 GPU 并行推文重写）",
                            flush=True,
                        )
                    except Exception as _e:
                        print(f"[pipeline] 释放辩论 Qwen 缓存跳过: {_e}", flush=True)
        else:
            print("[pipeline] pipeline.enabled=false，跳过人类门控，DPO 仍用标签 bot 池。", flush=True)
            source_counter = {}
            parse_failed_count = 0

        if dpo_target_user_ids is not None:
            # 辩论池 uid 来自人类节点（拟机人类），与 rewrite_ok_bot_ids（仅含 bot）不相交；此处全量进池，由 generate_data 用 uid_index 再过滤。
            dpo_for_gen = list(dpo_target_user_ids)
            pool_note = "辩论拟机人类全量"
        else:
            dpo_for_gen = _filter_uids_by_rewrite_ok(list(bot_ids), rewrite_ok_bot_ids)
            pool_note = "标签 bot 且 LLM 重写成功"
        n_pool0 = (len(dpo_target_user_ids) if dpo_target_user_ids is not None else len(bot_ids))
        print(
            f"[DPO][Epoch {epoch}] DPO 候选池({pool_note})={len(dpo_for_gen)}/{n_pool0}",
            flush=True,
        )
        if _strict_pipeline_enabled() and len(dpo_for_gen) == 0:
            raise RuntimeError(
                f"[DPOData][Epoch {epoch}] strict_success=true，DPO 候选 uid 为空，无法生成数据。"
                f" 若当前为「标签 bot 且 LLM 重写成功」池，说明全部 bot 重写未进入 replaced_tweet_dict；"
                f" 若为辩论人类池，请检查 label.csv 与 uid 是否一致。"
            )

        '''sample dpo dataset'''
        dpo_data_path = f"{dpo_dataset_path}/community_{COMM}/dpo_dataset_{epoch}.jsonl"
        os.makedirs(f"{dpo_dataset_path}/community_{COMM}/", exist_ok=True)
        if resume_ctx and resume_ctx.should_skip(epoch, "dpo_data"):
            print(f"[Resume][Epoch {epoch}] 跳过 DPO 数据生成，加载 {dpo_data_path}", flush=True)
            dpo_dataset = _load_dpo_dataset_file(dpo_data_path)
            print(f"==== Loaded dpo dataset with {len(dpo_dataset)} samples (resume) ====", flush=True)
        else:
            # 确保每块 GPU 至少采样 1 个 batch，避免小数据集（例如 8 条）时 samples_per_gpu 为 0 导致不采样
            samples_per_gpu = max(1, int(dpo_dataset_size / batch_size) // max(1, num_gpus))
            print(f"\n=== DEBUG: DPO数据生成参数 ===")
            print(f"dpo_dataset_size: {dpo_dataset_size}")
            print(f"batch_size: {batch_size}")
            print(f"num_gpus: {num_gpus}")
            print(f"samples_per_gpu计算: max(1, int({dpo_dataset_size} / {batch_size}) // {max(1, num_gpus)})")
            print(f"samples_per_gpu结果: {samples_per_gpu}")
            print(f"===============================\n")
            manager = Manager()
            queue = manager.Queue()
            processes = []
            
            # 准备 inputs_dict 用于传递给子进程
            inputs_dict = {
                "des_tensor": inputs[0],
                "tweets_tensor": inputs[1],
                "num_prop": inputs[2],
                "category_prop": inputs[3],
                "edge_index": inputs[4],
                "edge_type": inputs[5]
            }
            pl_for_sym = config.get("pipeline") or {}
            lam_sym = float(pl_for_sym.get("dpo_lambda_symbolic", 0.1))
            lam_rule = float(pl_for_sym.get("dpo_lambda_rule", 0.1))
            debate_map_norm: dict = {}
            for _dk, _dv in (debate_records_by_uid or {}).items():
                debate_map_norm[_norm_uid_key(_dk)] = _dv
            human_style_reference = None
            if bool(pl_for_sym.get("dpo_rule_rank_enabled", False)):
                from utils.rule_based_rank import load_human_style_reference, save_human_style_reference

                ref_path = os.path.join(
                    processed_data_folder, "human_style_reference_comm4.json"
                )
                if os.path.isfile(ref_path):
                    with open(ref_path, "r", encoding="utf-8") as _rf:
                        human_style_reference = json.load(_rf)
                else:
                    human_style_reference = load_human_style_reference(
                        COMM,
                        raw_data_folder=raw_data_folder,
                        processed_data_folder=processed_data_folder,
                    )
                    save_human_style_reference(human_style_reference, ref_path)
                    print(
                        f"[RuleRank] 已保存 human style reference: {ref_path} "
                        f"(n={human_style_reference.get('n_human_tweets', 0)})",
                        flush=True,
                    )
            config_dict = {
                "other_device": other_device,
                "detector_ckpt_path": det_ckpt,
                "dpo_target_user_ids": dpo_for_gen,
                "dpo_current_epoch": int(epoch),
                "debate_records_by_uid": debate_map_norm,
                "dpo_symbolic_global_stats": _build_dpo_symbolic_global_stats(
                    int(epoch),
                    pl_for_sym,
                    lam_sym,
                    len(debate_map_norm),
                ),
                "dpo_lambda_symbolic": lam_sym,
                "dpo_lambda_rule": lam_rule,
                "human_style_reference": human_style_reference,
            }

            for i, gpu_id in enumerate(free_gpus):
                p = Process(target=generate_data, args=(gpu_id, queue, samples_per_gpu, model_path, inputs_dict, config_dict, COMM))
                processes.append(p)
                p.start()
            
            for p in processes:
                p.join()
            bad_exit = [p.pid for p in processes if p.exitcode not in (0, None)]
            if bad_exit:
                _shutdown_mp_manager(manager)
                raise RuntimeError(f"[DPOData][Epoch {epoch}] 生成子进程异常退出: pids={bad_exit}")

            dpo_dataset = []
            for _ in range(len(processes)):
                try:
                    dpo_dataset.extend(queue.get(timeout=7200))
                except Exception as e:
                    _shutdown_mp_manager(manager)
                    raise RuntimeError(f"[DPOData][Epoch {epoch}] 等待 DPO 生成队列超时或异常: {e}") from e
            _shutdown_mp_manager(manager)
            for row in dpo_dataset:
                uid = row.get("dpo_target_uid")
                if uid is None:
                    continue
                sk = str(uid)
                if sk in debate_records_by_uid:
                    row["debate_record_human_gate"] = debate_records_by_uid[sk]
                    row["human_gate_salf_label"] = "bot"
                    meta = debate_records_by_uid[sk].get("debate_meta", {}) if isinstance(debate_records_by_uid[sk], dict) else {}
                    if not isinstance(meta, dict):
                        meta = {}
                    row["human_gate_debate_source"] = meta.get("source", "unknown")
                    row["human_gate_is_full_salf_debate"] = bool(meta.get("is_full_salf_debate", False))
                    row["human_gate_is_fallback"] = bool(meta.get("is_fallback", False))
                    row["human_gate_parse_failed"] = bool(
                        meta.get("parse_failed", False)
                        or (debate_records_by_uid[sk].get("parse_failed", False) if isinstance(debate_records_by_uid[sk], dict) else False)
                        or (
                            isinstance(debate_records_by_uid[sk], dict)
                            and isinstance(debate_records_by_uid[sk].get("judge_result"), dict)
                            and bool(debate_records_by_uid[sk]["judge_result"].get("parse_failed", False))
                        )
                    )
                    row["human_gate_debate_mode"] = meta.get("mode", "unknown")
            _print_evobot_dpo_traces(
                dpo_dataset,
                epoch,
                dpo_excluded_due_to_rewrite_fail=n_rw_fail,
                n_rewrite_ok=n_rw_ok,
                n_rewrite_fail=n_rw_fail,
                debate_source_counter=source_counter,
                debate_parse_failed_count=parse_failed_count,
            )
            _export_symbolic_style_jsonl(COMM, epoch, dpo_dataset)
            _print_symbolic_dpo_preference_stats(dpo_dataset)
            with open(dpo_data_path, "w", encoding="utf-8") as f:
                json.dump(dpo_dataset, f, ensure_ascii=False)
            print(f"==== Successfully build dpo dataset with {len(dpo_dataset)} samples! ====")
        if _strict_pipeline_enabled() and len(dpo_dataset) == 0:
            raise RuntimeError(
                f"[DPOData][Epoch {epoch}] strict_success=true，DPO 数据集为空，拒绝继续训练。"
            )

        ''' DPO training '''
        dpo_model_path = f"./models/DPO/community_{COMM}/merged_ckp_{epoch}"
        result_adapter_dir = f"./models/DPO/community_{COMM}/result_{epoch}"
        dpo_ckp_global = f"./models/DPO/DPO_ckp_{epoch}"
        if resume_ctx and resume_ctx.should_skip(epoch, "dpo_train"):
            print(f"[Resume][Epoch {epoch}] 跳过 DPO 训练（{dpo_model_path} 已存在）", flush=True)
            model_path = dpo_model_path
        else:
            for path in (result_adapter_dir, dpo_ckp_global, dpo_model_path):
                if os.path.isdir(path):
                    shutil.rmtree(path)
            # DPO 前重新探测显存。7B 训练至少要 20GiB 空闲；16GiB 装得下权重，装不下激活。
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            _log_gpu_processes(f"[DPO][Epoch {epoch}]")
            _prev_gen_dev = generator_device
            _dpo_min_free = 20 * (1024 ** 3)
            generator_device = _pick_generator_device_for_llm(
                other_device=other_device,
                generator_min_free_gib=20.0,
            )
            if _cuda_device_free_bytes(generator_device) < _dpo_min_free:
                print(
                    f"[DPO][Epoch {epoch}] {generator_device} 空闲不足 20GiB，"
                    f"先把检测器、图张量和 RoBERTa 放到 CPU 再选卡",
                    flush=True,
                )
                _free_cuda_for_symbolic_stage(
                    inputs, model_discriminator, feature_extract, other_device
                )
                _log_gpu_processes(f"[DPO][Epoch {epoch}] 卸载辅助模型后")
                generator_device = _pick_generator_device_for_llm(
                    other_device=other_device,
                    generator_min_free_gib=20.0,
                )
            if _cuda_device_free_bytes(generator_device) < _dpo_min_free:
                raise RuntimeError(
                    f"[DPO][Epoch {epoch}] {generator_device} 空闲 "
                    f"{_cuda_device_free_bytes(generator_device) / (1024 ** 3):.2f}GiB，"
                    f"不足 20GiB，拒绝加载 7B。"
                )
            if generator_device != _prev_gen_dev:
                print(
                    f"[DPO][Epoch {epoch}] LLM 设备切换: {_prev_gen_dev} → {generator_device}",
                    flush=True,
                )
            model_args = {
                "torch_dtype": PRECISION_MAPPING[config["llm_model"]["precision_bits"]],
                "device_map": {"": generator_device}
            }
            model_generator = Generator(model_path, **model_args)
            model_generator.model = get_peft_model(model_generator.model, peft_config)
            dpo_train_dataset = Dataset.from_list(
                [{"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]} for r in dpo_dataset]
            )
            # DPOConfig 全局复用：须在每个 epoch 构造 Trainer 前刷新 device 缓存（见 runtime_gpu.prepare_dpo_trainer_args）
            _prepare_dpo_trainer_args(DPO_config, generator_device)
            DPO_trainer = DPOTrainer(model=model_generator.model, 
                                    args=DPO_config, 
                                    processing_class=model_generator.tokenizer, 
                                    train_dataset=dpo_train_dataset
                                    )
            _disable_trainer_data_parallel(DPO_trainer, generator_device)
            DPO_trainer.train()
            DPO_trainer.save_model(result_adapter_dir)
            DPO_trainer.model.save_pretrained(dpo_ckp_global)
            model_generator.tokenizer.save_pretrained(dpo_ckp_global)

            # update generator
            merge_peft_adapters(adapter_dir=result_adapter_dir, output_path=dpo_model_path)
            model_path = dpo_model_path

            # 关键：无论是否启用符号化阶段，都先释放 DPO 训练期常驻显存。
            # 先把权重挪到 CPU，再拆掉 Trainer 和 accelerate 单例，避免下一轮子进程叠第二份 7B。
            try:
                DPO_trainer.model.to("cpu")
            except Exception as exc:
                print(f"[GPU] DPO 模型迁回 CPU 失败: {exc}", flush=True)
            try:
                DPO_trainer.accelerator.free_memory()
            except Exception as exc:
                print(f"[GPU] Accelerator.free_memory 失败: {exc}", flush=True)
            try:
                del DPO_trainer
            except Exception:
                pass
            try:
                model_generator.model.to("cpu")
            except Exception:
                pass
            try:
                del model_generator
            except Exception:
                pass
            _release_parent_cuda(f"epoch {epoch} DPO 结束")

        # --- 符号化（DPO 后必经二阶段，目的：在 merged_ckp 上二次优化拟真，见 build_symbolic_pairs 与小步 SFT；样本级辩论在构造符号对时使用）---
        sym_cfg = config.get("salf_symbolic") or {}
        symbolic_out = f"./models/DPO/community_{COMM}/merged_ckp_{epoch}_symbolic"
        if sym_cfg.get("enabled", False):
            if resume_ctx and resume_ctx.should_skip(epoch, "symbolic"):
                print(f"[Resume][Epoch {epoch}] 跳过符号化（{symbolic_out} 已存在）", flush=True)
                if _is_valid_hf_model_dir(symbolic_out):
                    model_path = symbolic_out
            else:
                max_sym = int(sym_cfg.get("max_samples", 0) or 0)
                optimizer_discriminator = run_symbolic_stage_with_offload(
                    comm=COMM,
                    epoch=epoch,
                    max_samples=max_sym,
                    strict_pipeline=_strict_pipeline_enabled(),
                    inputs=inputs,
                    model_discriminator=model_discriminator,
                    feature_extract=feature_extract,
                    other_device=other_device,
                    discriminator_cfg=config["discriminator"],
                    run_symbolic_subprocess=_run_symbolic_stage_subprocess,
                )
                if _is_valid_hf_model_dir(symbolic_out):
                    model_path = symbolic_out
                elif os.path.isdir(symbolic_out):
                    msg = f"[train] 检测到符号化目录存在但无有效模型文件: {symbolic_out}"
                    if _strict_pipeline_enabled():
                        raise RuntimeError(msg)
                    print(msg + "，忽略并沿用 DPO 合并模型。", flush=True)
        # 符号化不自动覆盖 model_path，除非上面对 symbolic_out 的 HF 校验通过（仍用 DPO merged 作为回退基座）
        _stats_p = f"./data/dpo_data/community_{COMM}/symbolic_stats_{epoch}.json"
        if os.path.isfile(_stats_p):
            try:
                with open(_stats_p, "r", encoding="utf-8") as _sf:
                    _symj = json.load(_sf)
                print(
                    f"[EvoTrace][Epoch {epoch}] symbolic_source_counter={_symj.get('symbolic_source_counter', {})} "
                    f"symbolic_stats_parse_failed~={_symj.get('parse_failed_count', 0)}",
                    flush=True,
                )
            except Exception as _e:
                print(f"[EvoTrace] 读取符号化统计跳过: {_e}", flush=True)
        print(
            f"[train][Epoch {epoch}] 下一轮 model_path={model_path} (HF 合法={_is_valid_hf_model_dir(model_path)}，"
            f"本轮 DPO 合并基座={dpo_model_path})",
            flush=True,
        )

