# Lightweight Generator wrapper for EvoBot
# Responsibilities:
# - load tokenizer and causal LM (AutoModelForCausalLM)
# - optionally accept device_map / torch_dtype / low_cpu_mem_usage via model_kwargs
# - expose .model and .tokenizer
# - provide generate_text(...) that returns a list[str]
# - helper methods: to(device), save_adapter(path)
from utils.hf_env import apply_hf_hub_endpoint

apply_hf_hub_endpoint()

from typing import Optional, Union, List, Dict, Any
# Optional 已包含在 typing 中
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import logging
import warnings

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

class Generator:
    def __init__(self,
                 model_path: str,
                 device: Optional[str] = None,
                 tokenizer_kwargs: Optional[Dict[str, Any]] = None,
                 model_kwargs: Optional[Dict[str, Any]] = None,
                 trust_remote_code: bool = False,
                 **extra_model_kwargs):
        """
        model_path: HF name or local checkpoint directory
        device: e.g. "cuda:1" or "cpu". If device is None and model_kwargs contains device_map, that will be used.
        tokenizer_kwargs: passed to AutoTokenizer.from_pretrained
        model_kwargs: passed to AutoModelForCausalLM.from_pretrained (e.g., torch_dtype, device_map, low_cpu_mem_usage)
        Note: train.py may call get_peft_model(...) on generator.model externally, so we don't enforce PEFT inside.
        """
        tokenizer_kwargs = tokenizer_kwargs or {}
        # 兼容老的调用方式：既支持传入 model_kwargs=dict(...)，也支持直接传 **{"torch_dtype": ..., "device_map": ...}
        base_model_kwargs = model_kwargs or {}
        base_model_kwargs.update(extra_model_kwargs)
        model_kwargs = base_model_kwargs

        self.model_path = model_path
        self.device = device
        self.trust_remote_code = trust_remote_code

        # Load tokenizer
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True, trust_remote_code=trust_remote_code, **tokenizer_kwargs)
        except Exception as e:
            raise RuntimeError(f"Failed to load tokenizer from {model_path}: {e}")

        # Ensure pad token for causal LM
        if getattr(self.tokenizer, "pad_token", None) is None:
            try:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            except Exception:
                pass

        # Load model
        try:
            # It's important to pass device_map / torch_dtype / low_cpu_mem_usage if provided in model_kwargs
            self.model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=trust_remote_code, **model_kwargs)
        except Exception as e:
            raise RuntimeError(f"Failed to load model from {model_path}: {e}")

        # Ensure config for training
        try:
            # When fine-tuning, disable use_cache to allow gradient updates properly
            self.model.config.use_cache = False
        except Exception:
            pass

        # If model_kwargs didn't include device_map, move model to device if provided
        if "device_map" not in model_kwargs:
            if device is not None:
                try:
                    self.model.to(device)
                except Exception as e:
                    warnings.warn(f"Moving model to device {device} failed: {e}")
        # If device is None and model was loaded with device_map, try to infer device for utility calls
        self._infer_model_device()

        # Put model in eval mode by default; training scripts should call model.train() as needed
        self.model.eval()

    def _infer_model_device(self):
        # Infer the device from model parameters if possible
        try:
            p = next(self.model.parameters())
            self.model_device = p.device
        except StopIteration:
            # No parameters? fallback to CPU
            self.model_device = torch.device("cpu")

    def generate_text(self,
                      prompts: Union[str, List[str]],
                      max_length: Optional[int] = None,
                      max_new_tokens: Optional[int] = None,
                      return_text: bool = True,
                      **generate_kwargs) -> List[str]:
        """
        Batch generate text. Returns list of strings.
        generate_kwargs are passed to model.generate (e.g., temperature, do_sample, repetition_penalty).
        """
        if isinstance(prompts, str):
            prompts = [prompts]

        # Tokenize (respect model tokenizer max length)
        # 安全获取 tokenizer max_length，避免溢出错误
        try:
            tokenizer_max_len = getattr(self.tokenizer, "model_max_length", 1024)
            # 如果值异常大（可能是未初始化的值），使用默认值
            if not isinstance(tokenizer_max_len, (int, float)) or tokenizer_max_len > 32767 or tokenizer_max_len < 1:
                tokenizer_max_len = 2048
            else:
                tokenizer_max_len = int(tokenizer_max_len)
        except (ValueError, OverflowError, TypeError):
            tokenizer_max_len = 2048
        
        # 确保 max_length 在合理范围内
        safe_max_length = min(int(tokenizer_max_len), 2048)
        inputs = self.tokenizer(prompts,
                                return_tensors="pt",
                                padding=True,
                                truncation=True,
                                max_length=safe_max_length)
        # Move inputs to model device
        try:
            device = getattr(self, "model_device", torch.device("cpu"))
            inputs = {k: v.to(device) for k, v in inputs.items()}
        except Exception:
            pass

        # Generate - 优先使用 max_new_tokens
        with torch.no_grad():
            gen_kwargs = dict(generate_kwargs)
            # 采样稳定性增强：避免 logits 数值异常导致 probability tensor 含 nan/inf/<0。
            if bool(gen_kwargs.get("do_sample", False)):
                gen_kwargs.setdefault("remove_invalid_values", True)
                gen_kwargs.setdefault("renormalize_logits", True)

            def _run_generate(_kwargs):
                if max_new_tokens is not None:
                    return self.model.generate(**inputs, max_new_tokens=max_new_tokens, **_kwargs)
                if max_length is not None:
                    # 如果 max_length 太大，转换为 max_new_tokens
                    if max_length > 2048:
                        input_len = inputs["input_ids"].shape[1]
                        _kwargs = dict(_kwargs)
                        _kwargs["max_new_tokens"] = min(max(max_length - input_len, 1), 512)
                        return self.model.generate(**inputs, **_kwargs)
                    return self.model.generate(**inputs, max_length=max_length, **_kwargs)
                # 默认使用 max_new_tokens=512
                return self.model.generate(**inputs, max_new_tokens=512, **_kwargs)

            try:
                outputs = _run_generate(gen_kwargs)
            except Exception as e:
                emsg = str(e).lower()
                is_sampling_assert = (
                    "device-side assert triggered" in emsg
                    or "probability tensor contains" in emsg
                    or "cuda error" in emsg
                )
                if is_sampling_assert and bool(gen_kwargs.get("do_sample", False)):
                    warnings.warn(
                        "Sampling generate failed with CUDA assert/probability issue; "
                        "fallback to greedy decoding for this batch."
                    )
                    if torch.cuda.is_available():
                        try:
                            torch.cuda.empty_cache()
                        except Exception:
                            pass
                    fallback_kwargs = dict(gen_kwargs)
                    fallback_kwargs["do_sample"] = False
                    fallback_kwargs.pop("temperature", None)
                    fallback_kwargs.pop("top_p", None)
                    fallback_kwargs.pop("top_k", None)
                    fallback_kwargs.pop("typical_p", None)
                    outputs = _run_generate(fallback_kwargs)
                else:
                    raise

        if return_text:
            decoded = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
            return decoded
        else:
            return outputs

    def to(self, device: str):
        """Move model to another device (useful if device_map not used)."""
        try:
            self.model.to(device)
            self.model_device = torch.device(device)
            self.device = device
        except Exception as e:
            raise RuntimeError(f"Failed to move model to {device}: {e}")

    def save_adapter(self, save_dir: str):
        """
        If model is a PeftModel, save adapter weights to save_dir.
        If model is AutoModelForCausalLM, raises.
        """
        try:
            if isinstance(self.model, PeftModel):
                self.model.save_pretrained(save_dir)
            else:
                raise RuntimeError("Model is not a PeftModel; nothing to save as adapter.")
        except Exception as e:
            raise RuntimeError(f"Failed to save adapter: {e}")

    def get_model(self):
        return self.model

    def get_tokenizer(self):
        return self.tokenizer