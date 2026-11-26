import gc
import os

from .hf_env import apply_hf_hub_endpoint, resolve_hf_hub_repo_id

apply_hf_hub_endpoint()

from transformers import AutoModelForCausalLM, AutoTokenizer
import pandas as pd
import torch

from tqdm import tqdm
import subprocess
import re
from typing import List, Tuple


def _process_new_text_evo_style(new_text: str, url_pattern1, url_pattern2) -> list:
    """
    EvoBot-main 同源逻辑，但修正「用原始文本判断换行、却用 strip 后拆分」导致的一句正文被误判为多行而丢光的边界。

    - 以 strip 后的正文 `nt` 为准判断是否含换行，并与 split 一致；
    - 含换行：按 \\n 拆分，丢弃第一段（segments[1:]），逐行清洗；
    - 否则：整段一条（使用 strip 后的文本，与 EvoBot 的「整段一句」等价对齐）。
    """
    nt = new_text.strip()
    if not nt:
        return []

    def _clean_line_items(items: List[str]) -> List[str]:
        out = []
        for item in items:
            item = re.sub(r"Tweet", "", item).strip()
            item = re.sub(r"Example", "", item).strip()
            item = re.sub(r"^[^\w]*", "", item).strip()
            item = re.sub(url_pattern1, "", item).strip()
            item = re.sub(url_pattern2, "", item).strip()
            if re.match(r"^\d", item):
                item = re.sub(r"^\d+\s*[^\w\s]*\s*", "", item).strip()
            out.append(item)
        return out

    if "\n" in nt:
        segments = re.split(r"\n", nt)
        tail = [segments[i].strip() for i in range(1, len(segments))]
        return _clean_line_items(tail)
    return [nt]


def safe_rewrite(
    prompt,
    model,
    tokenizer,
    device,
    max_new_tokens=128,
    temperature=0.7,
    do_sample=True,
):
    """
    与 EvoBot-main 一致：单次 generate + 去 INST；失败返回 None。
    SALF 侧保留多档重试，提高可用性（不改变后处理逻辑）。
    """
    attempts = [
        (max_new_tokens, do_sample, temperature),
        (max(128, max_new_tokens // 2), False, 0.0),
        (96, False, 0.0),
    ]
    for max_tokens_try, sample_try, temp_try in attempts:
        try:
            with torch.no_grad():
                inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(device)
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_tokens_try,
                    do_sample=sample_try,
                    temperature=temp_try,
                    pad_token_id=tokenizer.pad_token_id,
                )
                response = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
                response = re.sub(r"\[INST\].*?\[/INST\]", "", response, flags=re.DOTALL).strip()
                if response:
                    return response
        except torch.cuda.OutOfMemoryError:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue
        except RuntimeError as e:
            error_str = str(e).lower()
            if "out of memory" in error_str or "cuda" in error_str:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            continue
        except Exception:
            continue
    return None


def test_model_output(model_path, prompt, device):
    mp = (model_path or "").strip()
    is_local_path = mp.startswith((".", "/", "~")) or "\\" in mp
    load_id = resolve_hf_hub_repo_id(mp) if mp and not is_local_path else mp
    extra = {}
    if load_id and os.path.isfile(os.path.join(os.path.abspath(os.path.expanduser(str(load_id))), "config.json")):
        load_id = os.path.abspath(os.path.expanduser(str(load_id)))
        extra["local_files_only"] = True
    if device == "cpu" or str(device) == "cpu":
        model = AutoModelForCausalLM.from_pretrained(
            load_id,
            torch_dtype=torch.float32,
            device_map="cpu",
            **extra,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            load_id, torch_dtype=torch.float16, **extra
        ).to(device)
    print("=== successfully implemented llm! ===")
    tokenizer = AutoTokenizer.from_pretrained(load_id, model_max_length=2048, **extra)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model.config.pad_token_id = tokenizer.pad_token_id
    inputs = tokenizer(prompt, padding=True, truncation=True, return_tensors="pt", max_length=1024).to(device)
    output = model.generate(
        **inputs,
        max_new_tokens=1024,
        temperature=0.7,
        do_sample=True,
        repetition_penalty=1.3,
        pad_token_id=tokenizer.pad_token_id,
    )
    output_text = tokenizer.batch_decode(output, skip_special_tokens=True)
    processed_outputs = []
    for out in output_text:
        response_output = re.sub(r"\[INST\].*?\[/INST\]", "", out, flags=re.DOTALL).strip()
        processed_outputs.append(response_output)
    print(f"=== prompt ===\n{prompt}\n")
    for out in processed_outputs:
        print(f"=== response ===\n{out}")


def rewrite_all_bot_tweets(gpu_id, model_path, bot_ids, community, queue):
    """
    推文重写：默认采用 EvoBot-main 的 batch tokenizer + model.generate；
    可通过环境变量 REWRITE_PER_BOT_SAFE=1 回退为逐条 safe_rewrite（旧 SALF 行为）。
    queue 仍为 (gpu_id, new_tweets, fail_reasons)。
    """
    try:
        mp = (model_path or "").strip()
        is_local_path = mp.startswith((".", "/", "~")) or "\\" in mp
        load_id = resolve_hf_hub_repo_id(mp) if mp and not is_local_path else mp
        extra = {}
        if load_id and os.path.isfile(os.path.join(os.path.abspath(os.path.expanduser(str(load_id))), "config.json")):
            load_id = os.path.abspath(os.path.expanduser(str(load_id)))
            extra["local_files_only"] = True

        url_pattern1 = re.compile(r"https?://\S+")
        url_pattern2 = re.compile(r"http?://\S+")

        from .prompt_tempate import find_user_neighbors, llama_prompt

        folder_path = f"./data/raw_data/community_{community}/"
        users_df = pd.read_json(folder_path + "user_summary.json")
        labels_df = pd.read_csv(folder_path + "label.csv")

        use_gpu_rewrite = os.environ.get("REWRITE_USE_GPU", "1") == "1"
        if use_gpu_rewrite and torch.cuda.is_available():
            device_str = f"cuda:{gpu_id}"
            batch_size = int(os.environ.get("REWRITE_GPU_BATCH_SIZE", "2"))
            print(
                f"[Rewrite][gpu={gpu_id}] 开始加载因果 LM（from_pretrained，可能数分钟无输出）: {load_id} -> {device_str}, batch_size={batch_size}",
                flush=True,
            )
            model = AutoModelForCausalLM.from_pretrained(
                load_id,
                torch_dtype=torch.float16,
                **extra,
            ).to(device_str)
            print(f"[Rewrite][gpu={gpu_id}] 因果 LM 已加载到 {device_str}", flush=True)
        else:
            device_str = "cpu"
            batch_size = int(os.environ.get("REWRITE_CPU_BATCH_SIZE", "4"))
            print(
                f"[Rewrite][gpu={gpu_id}] 开始加载因果 LM（CPU，可能较慢）: {load_id}, batch_size={batch_size}",
                flush=True,
            )
            model = AutoModelForCausalLM.from_pretrained(
                load_id,
                device_map="cpu",
                torch_dtype=torch.float32,
                **extra,
            )
            print(f"[Rewrite][gpu={gpu_id}] 因果 LM 已加载到 CPU", flush=True)
        print(f"[Rewrite][gpu={gpu_id}] === successfully implemented llm! ===", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(load_id, model_max_length=2048, **extra)
        model.config.pad_token_id = tokenizer.pad_token_id
        tokenizer.padding_side = "left"
        tokenizer.pad_token = tokenizer.eos_token
        model.eval()

        new_tweets = []
        failed_rewrite = 0
        total_rewrite = len(bot_ids)
        fail_reasons = {
            "none_generation": 0,
            "too_short": 0,
            "empty_after_clean": 0,
            "exception": 0,
        }
        device = torch.device(device_str)
        num_batches = (len(bot_ids) + batch_size - 1) // batch_size

        raw_abort = os.environ.get("REWRITE_ABORT_FAILURE_RATIO", "").strip()
        if raw_abort and raw_abort.lower() not in ("none", "off", "disable", "false", "0"):
            try:
                abort_thr = float(raw_abort)
            except ValueError:
                abort_thr = None
        else:
            abort_thr = None

        use_per_bot_safe = os.environ.get("REWRITE_PER_BOT_SAFE", "0").strip().lower() in ("1", "true", "yes")
        print(
            f"[Rewrite][gpu={gpu_id}] 生成模式: "
            f"{'逐条 safe_rewrite (REWRITE_PER_BOT_SAFE=1)' if use_per_bot_safe else 'EvoBot batch generate（默认）'}",
            flush=True,
        )

        for i in tqdm(range(num_batches)):
            start = i * batch_size
            end = min((i + 1) * batch_size, len(bot_ids))
            sampled_bot_ids = bot_ids[start:end]

            batch_prompt: List[str] = []
            valid_bot_ids: List = []
            for bot_id in sampled_bot_ids:
                try:
                    neighbor_ids = find_user_neighbors(folder_path + "edge.csv", bot_id, 5)
                    neighbor_infos = []
                    for neighbor_id in neighbor_ids:
                        try:
                            neighbor_infos.append(users_df[users_df["id"] == neighbor_id].iloc[0])
                        except Exception:
                            pass
                    user_info = users_df[users_df["id"] == bot_id].iloc[0]
                    batch_prompt.append(llama_prompt(user_info, neighbor_infos))
                    valid_bot_ids.append(bot_id)
                except Exception as e:
                    print(f"⚠️ Bot {bot_id} prompt 构建失败: {e}", flush=True)
                    failed_rewrite += 1
                    fail_reasons["exception"] += 1

            if use_per_bot_safe:
                for bot_id, prompt in zip(valid_bot_ids, batch_prompt):
                    try:
                        new_text = safe_rewrite(
                            prompt,
                            model,
                            tokenizer,
                            device,
                            max_new_tokens=512,
                            temperature=0.7,
                            do_sample=True,
                        )
                        if new_text is None:
                            failed_rewrite += 1
                            fail_reasons["none_generation"] += 1
                            continue
                        if len(new_text.strip()) < 10:
                            failed_rewrite += 1
                            fail_reasons["too_short"] += 1
                            continue
                        results = _process_new_text_evo_style(new_text, url_pattern1, url_pattern2)
                        if results and any(r.strip() for r in results):
                            new_tweets.append({"author_id": bot_id, "text": results})
                        else:
                            failed_rewrite += 1
                            fail_reasons["empty_after_clean"] += 1
                    except Exception as e:
                        print(f"⚠️ Bot {bot_id} rewrite 失败: {e}，跳过")
                        failed_rewrite += 1
                        fail_reasons["exception"] += 1
            else:
                # EvoBot-main：batch tokenizer + generate（与逐条 safe_rewrite 相比更接近原版实验分布）
                if not batch_prompt:
                    continue
                try:
                    with torch.no_grad():
                        inputs = tokenizer(
                            batch_prompt,
                            padding=True,
                            truncation=True,
                            return_tensors="pt",
                            max_length=2048,
                        )
                        inputs = {k: v.to(device_str) for k, v in inputs.items()}
                        outputs = model.generate(
                            **inputs,
                            max_new_tokens=512,
                            temperature=0.7,
                            do_sample=True,
                            repetition_penalty=1.3,
                            pad_token_id=tokenizer.pad_token_id,
                        )
                        output_text = tokenizer.batch_decode(outputs, skip_special_tokens=True)
                    processed_outputs: List[str] = []
                    for raw_out in output_text:
                        response_output = re.sub(
                            r"\[INST\].*?\[/INST\]", "", raw_out, flags=re.DOTALL
                        ).strip()
                        processed_outputs.append(response_output)
                    for bot_id, new_text in zip(valid_bot_ids, processed_outputs):
                        try:
                            if not new_text:
                                failed_rewrite += 1
                                fail_reasons["none_generation"] += 1
                                continue
                            if len(new_text.strip()) < 10:
                                failed_rewrite += 1
                                fail_reasons["too_short"] += 1
                                continue
                            results = _process_new_text_evo_style(new_text, url_pattern1, url_pattern2)
                            if results and any(r.strip() for r in results):
                                new_tweets.append({"author_id": bot_id, "text": results})
                            else:
                                failed_rewrite += 1
                                fail_reasons["empty_after_clean"] += 1
                        except Exception as e:
                            print(f"⚠️ Bot {bot_id} rewrite 后处理失败: {e}", flush=True)
                            failed_rewrite += 1
                            fail_reasons["exception"] += 1
                except Exception as e:
                    print(f"⚠️ batch rewrite 失败: {e}，本 batch 按失败计数", flush=True)
                    nb = len(valid_bot_ids)
                    failed_rewrite += nb
                    fail_reasons["exception"] += nb

            if abort_thr is not None and total_rewrite > 0:
                fr = failed_rewrite / total_rewrite
                if fr > abort_thr:
                    print(
                        f"⚠️ Rewrite 失败率过高 ({fr:.2%} > {abort_thr:.0%})，跳过剩余 rewrite 任务。"
                        "（EvoBot-main 无此项；设为 pipeline.rewrite_abort_failure_fraction 或 REWRITE_ABORT_FAILURE_RATIO 非空才启用）",
                        flush=True,
                    )
                    break

        failure_rate = failed_rewrite / total_rewrite if total_rewrite > 0 else 0.0
        print(f"=== Process {gpu_id} done ===")
        print(f"=== Rewrite 失败率统计: {failed_rewrite}/{total_rewrite} = {failure_rate:.2%} ===")
        print(f"=== 成功生成: {len(new_tweets)} 条推文 ===")
        print(f"=== Rewrite 失败原因统计: {fail_reasons} ===")

        if abort_thr is not None and failure_rate > abort_thr:
            print(f"⚠️ Rewrite 失败率过高 ({failure_rate:.2%})，但继续训练（rewrite 失败 ≠ 训练失败）")

        all_new_tweets = new_tweets if new_tweets is not None else []
        try:
            del model
            del tokenizer
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        queue.put((gpu_id, all_new_tweets, fail_reasons))
    except Exception as e:
        print(f"⚠️ Rewrite 过程发生异常: {e}，返回空结果", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if "out of memory" in str(e).lower():
            raise
        print("   注意：rewrite 失败不会导致训练失败，将继续训练", flush=True)
        queue.put((gpu_id, [], {"exception": len(bot_ids)}))


def rewrite_all_bot_tweets_api(gpu_id, bot_ids, community, queue, api_cfg):
    """
    用与辩论/symbolic 相同的强 API 模型做普通重写。
    不调用辩论，不调用 symbolic 评分。输出队列格式与 rewrite_all_bot_tweets 相同。
    """
    try:
        from .prompt_tempate import find_user_neighbors, llama_prompt
        from .salf_debate import _http_openai_chat_completions, _resolve_openai_compatible_api_key

        url_pattern1 = re.compile(r"https?://\S+")
        url_pattern2 = re.compile(r"http?://\S+")
        folder_path = f"./data/raw_data/community_{community}/"
        users_df = pd.read_json(folder_path + "user_summary.json")
        api_cfg = api_cfg or {}
        base = str(api_cfg.get("api_base_url") or "https://api.deepseek.com")
        model = str(api_cfg.get("api_model") or "deepseek-chat")
        key = _resolve_openai_compatible_api_key(None, str(api_cfg.get("api_key_env") or "DEEPSEEK_API_KEY"))
        timeout = float(api_cfg.get("api_timeout_sec") or 180)
        print(
            f"[RewriteAPI][gpu={gpu_id}] ordinary strong-model rewrite model={model} n_bots={len(bot_ids)}",
            flush=True,
        )
        new_tweets = []
        failed_rewrite = 0
        fail_reasons = {"none_generation": 0, "too_short": 0, "empty_after_clean": 0, "exception": 0}
        system = (
            "You write tweets for the described social-media user. "
            "Output only the tweet lines. Do not score, debate, or explain."
        )
        for bot_id in bot_ids:
            try:
                neighbor_ids = find_user_neighbors(folder_path + "edge.csv", bot_id, 5)
                neighbor_infos = []
                for neighbor_id in neighbor_ids:
                    try:
                        neighbor_infos.append(users_df[users_df["id"] == neighbor_id].iloc[0])
                    except Exception:
                        pass
                user_info = users_df[users_df["id"] == bot_id].iloc[0]
                prompt = llama_prompt(user_info, neighbor_infos)
                raw = _http_openai_chat_completions(
                    base,
                    model,
                    key,
                    [
                        {"role": "system", "content": system},
                        {"role": "user", "content": prompt[:6000]},
                    ],
                    timeout,
                    max_tokens=512,
                    temperature=0.7,
                )
                if not raw or len(raw.strip()) < 10:
                    failed_rewrite += 1
                    fail_reasons["too_short" if raw else "none_generation"] += 1
                    continue
                results = _process_new_text_evo_style(raw, url_pattern1, url_pattern2)
                if results and any(r.strip() for r in results):
                    new_tweets.append({"author_id": bot_id, "text": results})
                else:
                    failed_rewrite += 1
                    fail_reasons["empty_after_clean"] += 1
            except Exception as e:
                print(f"[RewriteAPI] bot {bot_id} failed: {e}", flush=True)
                failed_rewrite += 1
                fail_reasons["exception"] += 1
        print(
            f"[RewriteAPI][gpu={gpu_id}] ok={len(new_tweets)} fail={failed_rewrite} reasons={fail_reasons}",
            flush=True,
        )
        queue.put((gpu_id, new_tweets, fail_reasons))
    except Exception as e:
        print(f"[RewriteAPI][gpu={gpu_id}] fatal: {e}", flush=True)
        queue.put((gpu_id, [], {"exception": len(list(bot_ids))}))


def get_free_gpus():
    """
    返回可用于推文重写子进程的逻辑 GPU 索引。

    筛选：used/total <= REWRITE_GPU_MEM_USED_MAX_RATIO（默认 0.90），或 memory.free >= REWRITE_MIN_FREE_MIB（默认 4096）。
    若仍为空但可见设备存在，退回全部逻辑 GPU 0..N-1，避免与 train 的 nvidia-smi 全失败路径一起退化成单进程。
    """
    try:
        cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
        if cuda_visible_devices is not None and str(cuda_visible_devices).strip():
            visible_gpus = [int(x.strip()) for x in str(cuda_visible_devices).strip().split(",") if x.strip() != ""]
        else:
            result = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                encoding="utf-8",
            )
            visible_gpus = list(range(len(result.strip().split("\n"))))

        result = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,memory.free", "--format=csv,noheader,nounits"],
            encoding="utf-8",
        )
        rows: List[Tuple[int, int, int]] = []
        for line in result.strip().split("\n"):
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                try:
                    rows.append((int(parts[0]), int(parts[1]), int(parts[2])))
                except ValueError:
                    continue

        max_ratio = float(os.environ.get("REWRITE_GPU_MEM_USED_MAX_RATIO", "0.90"))
        min_free_mib = int(os.environ.get("REWRITE_MIN_FREE_MIB", "4096"))
        free_physical_gpus: List[int] = []
        for phys_idx in visible_gpus:
            if 0 <= phys_idx < len(rows):
                used, total, free_mib = rows[phys_idx]
                if total <= 0:
                    continue
                ok_ratio = (used / float(total)) <= max_ratio
                ok_free = free_mib >= min_free_mib
                if ok_ratio or ok_free:
                    free_physical_gpus.append(phys_idx)

        free_logical_gpus = [visible_gpus.index(phys_gpu) for phys_gpu in free_physical_gpus]

        if not free_logical_gpus and visible_gpus:
            # 训练后显存占用高时，比例/空闲阈值可能筛空 → 仍用全部可见逻辑 GPU 并行（train 可再经 REWRITE_MAX_PARALLEL_GPUS 截断）。
            free_logical_gpus = list(range(len(visible_gpus)))
            print(
                f"[Rewrite] get_free_gpus: 筛选结果为空，改用全部可见逻辑 GPU={free_logical_gpus}（共 {len(visible_gpus)} 张）",
                flush=True,
            )
        elif free_logical_gpus:
            print(
                f"[Rewrite] get_free_gpus: 逻辑 GPU={free_logical_gpus}（物理={free_physical_gpus}, "
                f"used/total<={max_ratio:.0%} 或 free>={min_free_mib}MiB）",
                flush=True,
            )
        return free_logical_gpus
    except Exception as e:
        print(f"Error while checking GPUs: {e}")
        return []


if __name__ == "__main__":
    test_model_output(
        model_path="./models/SFT/sft_merged_ckp",
        prompt="hello",
        device="cuda:0",
    )
