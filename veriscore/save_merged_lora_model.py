# Copyright (c) Meta Platforms, Inc. and affiliates.

import argparse

from peft import PeftModel
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, AutoTokenizer


def save_merged_lora_model(base_path, lora_path, output_path ):
    base_model = AutoModelForCausalLM.from_pretrained(base_path, quantization_config=BitsAndBytesConfig(load_in_4bit=True))
    model = PeftModel.from_pretrained(base_model, lora_path)
    merged_model = model.merge_and_unload()
    merged_model.save_pretrained(output_path,  save_adapters=True, save_embedding_layers=True)
    AutoTokenizer.from_pretrained(base_path).save_pretrained(output_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-path", type=str)
    parser.add_argument("--lora-path", type=str)
    parser.add_argument("--output-path", type=str)
    args = parser.parse_args()
    save_merged_lora_model(args.base_path, args.lora_path, args.output_path)


"""
# example of commands
python veriscore/save_merged_lora_model.py --base-path=unsloth/llama-3-8b-Instruct-bnb-4bit --lora-path=SYX/llama3_based_claim_verifier --output-path=/checkpoint/amaia/explore/comem/models/merged_syx_llama3_based_claim_verifier


python veriscore/save_merged_lora_model.py --base-path=unsloth/mistral-7b-instruct-v0.2-bnb-4bit --lora-path=SYX/mistral_based_claim_extractor --output-path=/checkpoint/amaia/explore/comem/models/merged_syx_mistral_based_claim_extractor
"""
