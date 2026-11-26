import gc

import torch


def _free_cuda_for_symbolic_stage(inputs, model_discriminator, feature_extract, other_device: str) -> None:
    if not torch.cuda.is_available():
        return
    if not str(other_device).startswith("cuda"):
        return
    print("[train] 符号化前暂存：判别器 / 图张量 / RoBERTa → CPU，释放 GPU 供 Llama 二次 SFT", flush=True)
    if inputs is not None:
        for i in range(len(inputs)):
            t = inputs[i]
            if isinstance(t, torch.Tensor) and t.is_cuda:
                inputs[i] = t.detach().cpu()
    if model_discriminator is not None:
        try:
            model_discriminator.cpu()
        except Exception as e:
            print(f"[train] 判别器 .cpu() 跳过: {e}", flush=True)
    try:
        if feature_extract is not None and hasattr(feature_extract, "model"):
            feature_extract.model.to("cpu")
    except Exception as e:
        print(f"[train] RoBERTa pipeline → CPU 跳过: {e}", flush=True)
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def _restore_cuda_after_symbolic_stage(
    inputs,
    model_discriminator,
    feature_extract,
    other_device: str,
    discriminator_cfg: dict,
):
    if not torch.cuda.is_available():
        return None
    if not str(other_device).startswith("cuda"):
        return None
    dev = torch.device(other_device)
    print(f"[train] 符号化后恢复：图张量 / 判别器 / RoBERTa → {other_device}", flush=True)
    if inputs is not None:
        for i in range(len(inputs)):
            t = inputs[i]
            if isinstance(t, torch.Tensor):
                inputs[i] = t.to(dev, non_blocking=False)
    if model_discriminator is not None:
        model_discriminator.to(dev)
    optimizer = torch.optim.AdamW(
        model_discriminator.parameters(),
        lr=float(discriminator_cfg["lr"]),
        weight_decay=float(discriminator_cfg["weight_decay"]),
    )
    try:
        if feature_extract is not None and hasattr(feature_extract, "model"):
            feature_extract.model.to(dev)
    except Exception as e:
        print(f"[train] RoBERTa pipeline → GPU 跳过: {e}", flush=True)
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return optimizer


def run_symbolic_stage_with_offload(
    *,
    comm: int,
    epoch: int,
    max_samples: int,
    strict_pipeline: bool,
    inputs,
    model_discriminator,
    feature_extract,
    other_device: str,
    discriminator_cfg: dict,
    run_symbolic_subprocess,
):
    _free_cuda_for_symbolic_stage(inputs, model_discriminator, feature_extract, other_device)
    try:
        if strict_pipeline:
            run_symbolic_subprocess(comm, epoch, max_samples)
        else:
            try:
                run_symbolic_subprocess(comm, epoch, max_samples)
            except Exception as e:
                print(f"[train] 符号化/辩论式阶段失败，本轮沿用 DPO 合并模型: {e}", flush=True)
    finally:
        optimizer = _restore_cuda_after_symbolic_stage(
            inputs,
            model_discriminator,
            feature_extract,
            other_device,
            discriminator_cfg,
        )
    return optimizer
