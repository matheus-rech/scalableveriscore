# Copyright (c) Meta Platforms, Inc. and affiliates.

"""
This script is written to extract claims from the model responses.
model generations: /data/yixiao/atomic_claims/data/model_generation_decomposition/model_generations
"""

import os
import json
import argparse
from collections import defaultdict

import spacy
from tqdm import tqdm

from veriscore import utils
from .claim_extractor import ClaimExtractor
from .search_API import SearchAPI
from .claim_verifier import ClaimVerifier

from cluster.environment import get_global_rank, get_world_size, get_is_slurm_job, slurm_barrier, get_is_rank_zero

abstain_responses = ["I'm sorry, I cannot fulfill that request.",
                     "I'm sorry, I can't fulfill that request.",
                     "I'm sorry, but I cannot fulfill that request.",
                     "I'm sorry, but I can't fulfill that request.",
                     "Sorry, but I can't fulfill that request.",
                     "Sorry, I can't do that."]


class VeriScorer(object):

    def __init__(
        self,
        model_name_extraction="vllm_mistral_extract",
        extraction_llm_backend="vllm",
        extraction_prompt_format="finetuned",
        model_name_verification="peft_verify",
        verification_llm_backend="transformers",
        verification_prompt_format="finetuned",
        data_dir="./data",
        cache_dir="./data/cache",
        output_dir="./data_cache",
        label_n=3,
        search_res_num=5,
        matrix_cluster_id=None,
        matrix_rdv_dir=None,
        force_recompute=False,
    ):
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.cache_dir = cache_dir
        # if False, will try to reuse claim extraction / search / verification results if the output file is found
        self.force_recompute = force_recompute

        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(self.cache_dir, exist_ok=True)

        self.spacy_nlp = spacy.load('en_core_web_sm')

        self.system_message_extraction = "You are a helpful assistant who can extract verifiable atomic claims from a piece of text. Each atomic fact should be verifiable against reliable external world knowledge (e.g., via Wikipedia)"

        self.claim_extractor = ClaimExtractor(
            model_name_extraction, 
            cache_dir=self.cache_dir,
            llm_backend=extraction_llm_backend,
            prompt_format=extraction_prompt_format,
            matrix_cluster_id=matrix_cluster_id,
            matrix_rdv_dir=matrix_rdv_dir,
            )

        self.fetch_search = SearchAPI(self.data_dir)

        demon_dir = os.path.join(self.data_dir, 'demos')
        self.model_name_verification = model_name_verification
        self.claim_verifier = ClaimVerifier(
            model_name=model_name_verification, 
            label_n=label_n,
            cache_dir=self.cache_dir, 
            demon_dir=demon_dir,
            llm_backend=verification_llm_backend,
            prompt_format=verification_prompt_format,
            matrix_cluster_id=matrix_cluster_id,
            matrix_rdv_dir=matrix_rdv_dir,
            )
        self.label_n = label_n
        self.search_res_num = search_res_num

    def get_veriscore(self, data, input_file_name):

        def try_loading_result(file_path, expected_length, step_name):
            if self.force_recompute or not os.path.isfile(file_path):
                return None
            try:
                data = utils.load_from_jsonl(file_path)
                assert len(data) == expected_length, f"{step_name} result length mismatch!"
                print(f"Loaded {step_name} output for rank", rank)
                return data
            except Exception as ex:
                print(f"{step_name} output is present but there's an error loading it:", ex)
            return None

        rank = get_global_rank()

        ### extract claims ###
        output_file = f"claims_{input_file_name}_rank_{rank}.jsonl"
        output_path = os.path.join(self.output_dir, output_file)
        extracted_claims = try_loading_result(output_path, len(data), "claim extraction")
        if not extracted_claims:
            extracted_claims = []
            with open(output_path, "w") as f:
                for dict_item in tqdm(data):
                    response = dict_item["response"]
                    prompt_source = dict_item["prompt_source"]
                    model = dict_item["model"]

                    # skip abstained responses
                    if response.strip() in abstain_responses:
                        output_dict = {"question": question.strip(),
                                    "response": response.strip(),
                                    "abstained": True,
                                    "prompt_source": prompt_source,
                                    "model": model, }
                        f.write(json.dumps(output_dict) + "\n")
                        continue

                    if "question" in dict_item and dict_item["question"]:
                        question = dict_item["question"]
                        snippet_lst, claim_list, all_claims, prompt_tok_cnt, response_tok_cnt = self.claim_extractor.qa_scanner_extractor(
                            question, response)
                    else:
                        question = ''
                        snippet_lst, claim_list, all_claims, prompt_tok_cnt, response_tok_cnt = self.claim_extractor.non_qa_scanner_extractor(
                            response)

                    # write output
                    output_dict = {"question": question.strip(),
                                "prompt_source": prompt_source,
                                "response": response.strip(),
                                "prompt_tok_cnt": prompt_tok_cnt,
                                "response_tok_cnt": response_tok_cnt,
                                "model": model,
                                "abstained": False,  # "abstained": False, "abstained": True
                                "claim_list": claim_list,
                                "all_claims": all_claims
                                }
                    f.write(json.dumps(output_dict) + "\n")
                    extracted_claims.append(output_dict)

            print(f"claim extraction is done! saved to {output_path}")

        output_file = f"evidence_{input_file_name}_rank_{rank}.jsonl"
        output_path = os.path.join(self.output_dir, output_file)
        searched_evidence_dict = try_loading_result(output_path, len(extracted_claims), "evidence search")
        if not searched_evidence_dict:
            searched_evidence_dict = []
            with open(output_path, "w") as f:
                for dict_item in tqdm(extracted_claims):
                    if dict_item['abstained']:
                        f.write(json.dumps(dict_item) + "\n")
                        searched_evidence_dict.append(dict_item)
                        continue

                    claim_lst = dict_item["all_claims"]
                    if claim_lst == ["No verifiable claim."]:
                        dict_item["claim_search_results"] = []
                        f.write(json.dumps(dict_item) + "\n")
                        searched_evidence_dict.append(dict_item)
                        continue
                    claim_snippets = self.fetch_search.get_snippets(claim_lst)
                    dict_item["claim_search_results"] = claim_snippets
                    searched_evidence_dict.append(dict_item)
                    f.write(json.dumps(dict_item) + "\n")
                    f.flush()
            print(f"evidence searching is done! saved to {output_path}")

        output_dir = os.path.join(args.output_dir, 'model_output')
        os.makedirs(output_dir, exist_ok=True)
        output_file = f'verification_{input_file_name}_{self.label_n}_rank_{rank}.jsonl'
        output_path = os.path.join(output_dir, output_file)

        model_domain_triplet_dict = defaultdict(
            lambda: defaultdict(list))  # triplet = [[supported, total, # of sentences], ...]

        total_prompt_tok_cnt = 0
        total_resp_tok_cnt = 0

        with open(output_path, "w") as f:
            for dict_item in tqdm(searched_evidence_dict):

                model_name = dict_item['model']
                domain = dict_item['prompt_source']
                claim_search_results = dict_item["claim_search_results"]

                if dict_item['abstained']:
                    f.write(json.dumps(dict_item) + "\n")
                    continue

                claim_verify_res_dict, prompt_tok_cnt, response_tok_cnt = self.claim_verifier.verifying_claim(
                    claim_search_results, search_res_num=args.search_res_num)
                dict_item["claim_verification_result"] = claim_verify_res_dict

                f.write(json.dumps(dict_item) + "\n")

                total_prompt_tok_cnt += prompt_tok_cnt
                total_resp_tok_cnt += response_tok_cnt

                ## for VeriScore calculation
                triplet = [0, 0, 0]
                triplet[1] = len(dict_item['all_claims'])
                triplet[2] = len(dict_item['claim_list'])
                if not dict_item['claim_search_results']:
                    triplet[0] = 0
                else:
                    for claim_veri_res in dict_item['claim_verification_result']:
                        if claim_veri_res['verification_result'] == "supported":
                            triplet[0] += 1
                model_domain_triplet_dict[domain][model_name].append(triplet)

        print(f"claim verification is done! saved to {output_path}")
        utils.get_veriscore(model_domain_triplet_dict)
        print(f"Total cost: {total_prompt_tok_cnt * 10 / 1e6 + total_resp_tok_cnt * 30 / 1e6}")

        slurm_barrier(0)
        if get_is_slurm_job() and get_is_rank_zero():
            output_file = f'verification_{input_file_name}_{self.label_n}.jsonl'
            output_path = os.path.join(output_dir, output_file)
            with open(output_path, "w") as w_f:
                for r in range(get_world_size()):
                    shard_file = f'verification_{input_file_name}_{self.label_n}_rank_{r}.jsonl'
                    shard_path = os.path.join(output_dir, shard_file)
                    with open(shard_path, "r") as r_f:
                        for line in r_f:
                            w_f.write(line)
            model_domain_triplet_dict = defaultdict(lambda: defaultdict(list))
            with open(output_path, "r") as f:
                for line in f:
                    dict_item = json.loads(line)
                    ## for VeriScore calculation
                    model_name = dict_item['model']
                    domain = dict_item['prompt_source']
                    triplet = [0, 0, 0]
                    triplet[1] = len(dict_item['all_claims'])
                    triplet[2] = len(dict_item['claim_list'])
                    if not dict_item['claim_search_results']:
                        triplet[0] = 0
                    else:
                        for claim_veri_res in dict_item['claim_verification_result']:
                            if claim_veri_res['verification_result'] == "supported":
                                triplet[0] += 1
                    model_domain_triplet_dict[domain][model_name].append(triplet)
            output_file = f"metrics_{input_file_name}.txt"
            output_path = os.path.join(self.output_dir, output_file)
            print(f"Aggregated metrics are ready! Saved to {output_path}")
            with open(output_path, "w") as f:
                f.write(utils.get_veriscore(model_domain_triplet_dict))

    def verify(self, question=None, response=None, search_res_num=10, last_sentence_only=False):
        """
        Single question and answer verification
        Given a question and a response, will produce the number of supported claims in the response and the number
        of non supported claims in a tuple (n_supported, n_non_supported).
        If the model makes no verifiable claims, will return (0, 0)
        """
        if response.strip() in abstain_responses: 
            return 0.0, 0.0
        if question and len(question) > 0:
            snippet_lst, claim_list, all_claims, prompt_tok_cnt, response_tok_cnt = self.claim_extractor.qa_scanner_extractor(
                question, response, last_sentence_only=last_sentence_only
            )
        else:
            snippet_lst, claim_list, all_claims, prompt_tok_cnt, response_tok_cnt = self.claim_extractor.non_qa_scanner_extractor(
                response, last_sentence_only=last_sentence_only
            )
        if all_claims == ["No verifiable claim."]:
            return 0.0, 0.0
        claim_snippets = self.fetch_search.get_snippets(all_claims)

        claim_verify_res_dict, prompt_tok_cnt, response_tok_cnt = self.claim_verifier.verifying_claim(claim_snippets, search_res_num=search_res_num)
        n_supported = 0
        n_all_claims = len(all_claims)
        n_claim_list = len(claim_list)
        for claim_veri_res in claim_verify_res_dict:
            if claim_veri_res['verification_result'] == "supported":
                n_supported += 1
        return n_supported, n_all_claims, claim_verify_res_dict


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default='./data')
    parser.add_argument("--input_file", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default='./outputs')
    parser.add_argument("--cache_dir", type=str, default='./data/cache')
    parser.add_argument("--model_name_extraction", type=str, default="vllm_mistral_extract")
    parser.add_argument("--model_name_verification", type=str, default="peft_verify")
    parser.add_argument("--label_n", type=int, default=3, choices=[2, 3])
    parser.add_argument("--search_res_num", type=int, default=10)
    parser.add_argument("--extraction_llm_backend", type=str, choices=["unsloth", "vllm", "matrix", "commercial"], default="vllm")
    parser.add_argument("--verification_llm_backend", type=str, choices=["transformers", "unsloth", "vllm", "matrix", "commercial"], default="transformers")
    parser.add_argument("--extraction_prompt_format", type=str, choices=["finetuned", "few-shot-qa", "few-shot-non-qa"], default="finetuned")
    parser.add_argument("--verification_prompt_format", type=str, choices=["finetuned", "few-shot"], default="finetuned")
    parser.add_argument("--matrix_cluster_id", type=str, default=None)
    parser.add_argument("--matrix_rdv_dir", type=str, default=None)
    parser.add_argument("--force_recompute", action='store_true')
    args = parser.parse_args()

    vs = VeriScorer(
        model_name_extraction=args.model_name_extraction,
        model_name_verification=args.model_name_verification,
        extraction_llm_backend=args.extraction_llm_backend,
        extraction_prompt_format=args.extraction_prompt_format,
        verification_llm_backend=args.verification_llm_backend,
        verification_prompt_format=args.verification_prompt_format,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        label_n=args.label_n,
        search_res_num=args.search_res_num,
        matrix_cluster_id=args.matrix_cluster_id,
        matrix_rdv_dir=args.matrix_rdv_dir,
        force_recompute=args.force_recompute,
    )

    if os.path.exists(args.input_file):
        # use absolute path if it exists -- doesn't require the input to be copied to data_dir
        input_file_name = "".join(os.path.basename(args.input_file).split('.')[:-1])
        input_path = args.input_file
    else:
        input_file_name = "".join(args.input_file.split('.')[:-1])
        input_path = os.path.join(args.data_dir, args.input_file)
    with open(input_path, "r") as f:
        data = [json.loads(x) for x in f.readlines() if x.strip()]
        data = utils.split_list(data, get_world_size(),  get_global_rank())

    import time
    t0 = time.time()
    vs.get_veriscore(data, input_file_name)
    t1 = time.time()
    print(f"TOOK TOTAL OF {t1-t0}")
