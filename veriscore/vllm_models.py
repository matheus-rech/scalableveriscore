# Copyright (c) Meta Platforms, Inc. and affiliates.

import os

try:
    from vllm.lora.request import LoRARequest

    vllm_available = True
except Exception as e:
    print(f"VLLM not installed: {e}")
    vllm_available = False


if os.path.exists("/checkpoint/amaia/explore/comem/models/"):
    base_path = "/checkpoint/amaia/explore/comem/models/"
elif os.path.exists("/checkpoint/comem/huggingface_models"):
    base_path = "/checkpoint/comem/huggingface_models"
else:
    vllm_available = False

if vllm_available:
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    available_vllm_models = {
        "vllm_mistral_extract": {
            "model": "/checkpoint/comem/huggingface_models/mistral-7b-instruct-v0.2-bnb-4bit",
            "tensor_parallel_size": 1,
            "quantization": "bitsandbytes",
            "load_format": "bitsandbytes",
            "gpu_memory_utilization": 0.4,  # since we want 2 models running, only use half the resources
            "enable_lora": True,
            "max_lora_rank": 32,
        },
        "peft_verify": {
            "model": "unsloth/llama-3-8b-Instruct-bnb-4bit",
            "quantization": "bitsandbytes",
            "lora_module": "SYX/llama3_based_claim_verifier",
        },
    }

    available_loras = {
        "vllm_mistral_extract": LoRARequest(
            "sql_adapter", 2, "/checkpoint/comem/huggingface_models/mistral_based_claim_extractor"
        ),
    }

else:
    available_vllm_models = {}
    available_loras = {}
