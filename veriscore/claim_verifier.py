# Copyright (c) Meta Platforms, Inc. and affiliates.

import os
import json
import typing as tp
from .get_response import GetResponse
from cluster.environment import get_local_rank, get_gpus_per_task

from .vllm_models import available_vllm_models, vllm_available, available_loras
if vllm_available:
    from vllm import LLM, SamplingParams

try:
    import asyncio
    from matrix import Cli
    from matrix.client import query_llm
    from matrix.client.endpoint_cache import EndpointCache
    matrix_ok = True
    matrix_error = None
except Exception as e:
    matrix_ok = False
    matrix_error = str(e)


class ClaimVerifier():

    def __init__(
        self,
        model_name,
        label_n=2,
        cache_dir="./data/cache/",
        demon_dir="data/demos/",
        llm_backend: tp.Literal["transformers", "unsloth", "vllm", "matrix", "commercial"] = "transformers",
        prompt_format: tp.Literal["finetuned", "few-shot"] = "finetuned",
        matrix_cluster_id=None,
        matrix_rdv_dir=None,
    ):
        self.llm_backend = llm_backend
        self.prompt_format = prompt_format
        self.model = None
        self.model_name = model_name
        self.label_n = label_n

        self.endpoint_cache = None
        self.vllm=None

        cache_dir = os.path.join(cache_dir, model_name)
        os.makedirs(cache_dir, exist_ok=True)
        self.cache_file = os.path.join(cache_dir, "claim_verification_cache.json")

        self.demon_path = os.path.join(demon_dir, 'few_shot_examples.jsonl')
        self.system_message = "You are a helpful assistant who can verify the truthfulness of a claim against reliable external world knowledge."
        self.prompt_initial_temp = self.get_initial_prompt_template()
        self.alpaca_prompt = open(os.path.join(os.path.dirname(__file__), "../prompt/verification_alpaca_template.txt"), "r").read()
        self.instruction = open(os.path.join(os.path.dirname(__file__), "../prompt/verification_instruction_binary_no_demo.txt"), "r").read()

        if llm_backend == "matrix":
            self.cluster_name = matrix_cluster_id or f"{os.environ['USER']}_cluster"
            self.rdv_dir = matrix_rdv_dir or f"{os.environ['HOME']}/.matrix"
            cluster_info = Cli(self.cluster_name, self.rdv_dir).cluster.cluster_info()
            metadata = Cli(self.cluster_name, self.rdv_dir).get_app_metadata(app_name=model_name)
            self.model_name = metadata["model_name"]
            self.app_name=metadata["name"]
            endpoint_template = f"{{host}}:{cluster_info.grpc_port}" if metadata["use_grpc"] else f"http://{{host}}:{cluster_info.http_port}/{self.app_name}/v1"
            self.endpoint_cache = EndpointCache(
                cluster_info=cluster_info,
                app_name=model_name,
                endpoint_template = endpoint_template,
            )
        elif llm_backend == "vllm":
            llm_kwargs = available_vllm_models[model_name]
            os.environ["CUDA_VISIBLE_DEVICES"] = str(get_local_rank())
            self.vllm = LLM(**llm_kwargs)
            tokenizer = self.vllm.get_tokenizer()
            self.sampling_params = SamplingParams(
                temperature=0,
                max_tokens=10,
                stop_token_ids=[tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|eot_id|>")],
            )
        elif llm_backend == "transformers":
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, BitsAndBytesConfig, AutoTokenizer

            assert model_name.lower() == "peft_verify", "The HF transformers backend should only be used for the VeriScore finetuned claim verifier"
            llm_kwargs = available_vllm_models[model_name]
            if llm_kwargs["quantization"] == "bitsandbytes":
                base_model = AutoModelForCausalLM.from_pretrained(
                    llm_kwargs["model"],
                    quantization_config=BitsAndBytesConfig(load_in_4bit=True),
                    device_map=get_local_rank(),
                )
            else:
                base_model = AutoModelForCausalLM.from_pretrained(
                    llm_kwargs["model"], device_map=get_local_rank()
                )
            self.tokenizer = AutoTokenizer.from_pretrained(llm_kwargs["model"])
            # We need to use torch_device here. See https://github.com/huggingface/peft/issues/2193
            self.model = PeftModel.from_pretrained(
                base_model, llm_kwargs["lora_module"], torch_device=f'cuda:{get_local_rank()}'
            )
        elif llm_backend == "unsloth":
            os.environ["CUDA_VISIBLE_DEVICES"] = str(get_local_rank())
            from unsloth import FastLanguageModel

            self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                model_name=model_name,
                max_seq_length=2048,
                dtype=None,
                load_in_4bit=True,
            )
            FastLanguageModel.for_inference(self.model)
            self.tokenizer.padding_side = "left"
        elif llm_backend == "commercial":
            self.get_model_response = GetResponse(cache_file=self.cache_file,
                                                  model_name=model_name,
                                                  max_tokens=1000,
                                                  temperature=0)
        else:
            raise ValueError(f"Unknown llm_backend: {llm_backend}")

    def get_instruction_template(self):
        prompt_temp = ''
        if self.label_n == 2 and "claude" in self.model_name:
            prompt_temp = open(os.path.join(os.path.dirname(__file__), "../prompt/verification_instruction_claude_binary.txt"), "r").read()
        elif self.label_n == 3 and "claude" in self.model_name:
            prompt_temp = open(os.path.join(os.path.dirname(__file__), "../prompt/verification_instruction_claude_trinary.txt"), "r").read()
        elif self.label_n == 2 and "claude" not in self.model_name:
            prompt_temp = open(os.path.join(os.path.dirname(__file__), "../prompt/verification_instruction_binary.txt"), "r").read()
        elif self.label_n == 3 and "claude" not in self.model_name:
            prompt_temp = open(os.path.join(os.path.dirname(__file__), "../prompt/verification_instruction_trinary.txt"), "r").read()
        return prompt_temp

    def get_initial_prompt_template(self):
        prompt_temp = self.get_instruction_template()
        with open(self.demon_path, "r") as f:
            example_data = [json.loads(line) for line in f if line.strip()]
        element_lst = []
        for dict_item in example_data:
            claim = dict_item["claim"]
            search_result_str = dict_item["search_result"]
            human_label = dict_item["human_label"]
            if self.label_n == 2:
                if human_label == "support":
                    human_label = "Supported."
                else:
                    human_label = "Unsupported."
            if "claude" in self.model_name:
                element_lst.extend([search_result_str, claim, human_label])
            else:
                element_lst.extend([claim, search_result_str, human_label])

        prompt_few_shot = prompt_temp.format(*element_lst)

        if "claude" in self.model_name:
            self.your_task = "Your task:\n\n{search_results}\n\nClaim: {claim}\n\nTask: Given the search results above, is the claim supported or unsupported? Mark your decision with ### signs.\n\nYour decision:"
        else:
            self.your_task = "Your task:\n\nClaim: {claim}\n\n{search_results}\n\nYour decision:"

        """
        choose system message
        """
        if self.label_n == 2:
            self.system_message = "You are a helpful assistant who can judge whether a claim is supported by the search results or not."
        elif self.label_n == 3:
            self.system_message = "You are a helpful assistant who can judge whether a claim is supported or contradicted by the search results, or whether there is no enough information to make a judgement."

        return prompt_few_shot

    def verifying_claim(self, claim_snippets_dict, search_res_num=5, cost_estimate_only=False):
        """
        search_snippet_lst = [{"title": title, "snippet": snippet, "link": link}, ...]
        """
        prompt_tok_cnt, response_tok_cnt = 0, 0
        out_lst = []
        claim_verify_res_dict = {}

        if self.llm_backend in ["vllm", "matrix"]:
            claims = []
            search_res_strs = []
            formatted_input = []
            for claim, search_snippet_lst in claim_snippets_dict.items():
                search_res_str = ""
                search_cnt = 1
                for search_dict in search_snippet_lst[:search_res_num]:
                    search_res_str += f'Search result {search_cnt}\nTitle: {search_dict["title"].strip()}\nLink: {search_dict["link"].strip()}\nContent: {search_dict["snippet"].strip()}\n\n'
                    search_cnt += 1
                search_res_strs.append(search_res_str)
                claims.append(claim)

                if self.prompt_format == "finetuned":
                    usr_input = f"Claim: {claim.strip()}\n\n{search_res_str.strip()}"
                    formatted_input.append(self.alpaca_prompt.format(self.instruction, usr_input))
                else:
                    prompt_tail = self.your_task.format(
                        claim=claim,
                        search_results=search_res_str.strip(),
                    )
                    prompt = f"{self.prompt_initial_temp}\n\n{prompt_tail}"
                    request = [
                        {
                            "role": "system",
                            "content": "You are a helpful assistant",
                        },
                        {
                            "role": "user",
                            "content": prompt,
                        },
                    ]
                    formatted_input.append(request)

            if self.llm_backend == "vllm":
                if self.prompt_format == "finetuned":
                    outputs = self.vllm.generate(
                        formatted_input,
                        self.sampling_params,
                        use_tqdm=False,
                        # lora_request=self.lora,
                    )
                else:
                    outputs = self.vllm.chat(
                        formatted_input,
                        self.sampling_params,
                        use_tqdm=False,
                        # lora_request=self.lora,
                    )
                responses = [_o.outputs[0].text for _o in outputs]

            if self.llm_backend == "matrix":
                tasks = [query_llm.make_request(
                    url='',
                    model=self.model_name,
                    data={"prompt": f_input} if self.prompt_format == "finetuned" else {"messages": f_input},
                    app_name=self.app_name,
                    max_tokens=10,
                    temperature=0.0,
                    logprobs=False,
                    # multiplexed_model_id= "",
                    endpoint_cache=self.endpoint_cache,
                ) for f_input in formatted_input]
                results = asyncio.run(asyncio.gather(*tasks))
                for r in results:
                    if 'text' not in r['response']:
                        raise ValueError(f"matrix didn't return a response: {r['response']}")
                responses = [result['response']['text'][0] for result in results]

            clean_outputs = [_r.split("<|end_header_id|>\n\n")[-1].replace("<|eot_id|>", "").strip().replace("#", "").split(".")[0].lower() for _r in responses]
            out_lst = [
                {"claim": _claim,
                "search_results": _search_res_str,
                "verification_result": _clean_output}
                for _claim, _search_res_str, _clean_output in zip(claims, search_res_strs, clean_outputs)]
            return out_lst, 0, 0

        else:
            # self.llm_backend in ["unsloth", "commercial"]
            for claim, search_snippet_lst in claim_snippets_dict.items():
                search_res_str = ""
                search_cnt = 1
                for search_dict in search_snippet_lst[:search_res_num]:
                    search_res_str += f'Search result {search_cnt}\nTitle: {search_dict["title"].strip()}\nLink: {search_dict["link"].strip()}\nContent: {search_dict["snippet"].strip()}\n\n'
                    search_cnt += 1
                if self.llm_backend in ["transformers", "unsloth"]:
                    usr_input = f"Claim: {claim.strip()}\n\n{search_res_str.strip()}"
                    formatted_input = self.alpaca_prompt.format(self.instruction, usr_input)

                    inputs = self.tokenizer(formatted_input, return_tensors="pt").to(f"cuda:{get_local_rank() % get_gpus_per_task()}")
                    output = self.model.generate(**inputs,
                                                max_new_tokens=10,
                                                use_cache=True,
                                                eos_token_id=[self.tokenizer.eos_token_id,
                                                            self.tokenizer.convert_tokens_to_ids("<|eot_id|>")],
                                                pad_token_id=self.tokenizer.eos_token_id,
                                                do_sample=False,
                                                )
                    response = self.tokenizer.batch_decode(output)
                    clean_output = ' '.join(response).split("<|end_header_id|>\n\n")[
                        -1].replace("<|eot_id|>", "").strip()
                else:
                    assert self.llm_backend == "commercial", f"unknown llm_backend: {self.llm_backend}"
                    prompt_tail = self.your_task.format(
                        claim=claim,
                        search_results=search_res_str.strip(),
                    )
                    prompt = f"{self.prompt_initial_temp}\n\n{prompt_tail}"
                    response, prompt_tok_num, response_tok_num = self.get_model_response.get_response(self.system_message,
                                                                                                    prompt,
                                                                                                    cost_estimate_only=cost_estimate_only)
                    prompt_tok_cnt += prompt_tok_num
                    response_tok_cnt += response_tok_num

                    clean_output = response.replace("#", "").split(".")[0].lower() if response is not None else None
                claim_verify_res_dict = {"claim": claim,
                                        "search_results": search_res_str,
                                        "verification_result": clean_output}
                out_lst.append(claim_verify_res_dict)
            return out_lst, prompt_tok_cnt, response_tok_cnt
