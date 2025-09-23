# Copyright (c) Meta Platforms, Inc. and affiliates.

import os
import regex
import pdb
import json
import typing as tp

import spacy
from tqdm import tqdm
from .get_response import GetResponse
from cluster.environment import get_local_rank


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


class ClaimExtractor():

    def __init__(
        self,
        model_name,
        cache_dir="./data/cache/",
        llm_backend: tp.Literal["unsloth", "vllm", "matrix", "commercial"] = "unsloth",
        prompt_format: tp.Literal["finetuned", "few-shot-qa", "few-shot-non-qa"] = "finetuned",
        matrix_cluster_id=None,
        matrix_rdv_dir=None,
    ):
        self.llm_backend = llm_backend
        self.prompt_format = prompt_format
        self.model = None

        self.endpoint_cache = None
        self.vllm=None

        self.alpaca_prompt = open(os.path.join(os.path.dirname(__file__), '../prompt/extraction_alpaca_template.txt'), "r").read()
        self.llama_instruct_prompt = open(os.path.join(os.path.dirname(__file__), '../prompt/extraction_qa_template_llama.txt'), "r").read()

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
            self.sampling_params = SamplingParams(
                temperature=0,
                max_tokens=1000,
            )
            self.vllm = LLM(**llm_kwargs)
            if model_name in available_loras:
                self.lora = available_loras[model_name]
            else:
                self.lora = None
        elif llm_backend == "unsloth":
            os.environ["CUDA_VISIBLE_DEVICES"] = str(get_local_rank())
            from unsloth import FastLanguageModel
            self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                model_name=model_name,
                max_seq_length=1024,
                dtype=None,
                load_in_4bit=True,
            )
            FastLanguageModel.for_inference(self.model)
            self.model = self.model.to("cuda")
        elif llm_backend == "commercial":
            cache_dir = os.path.join(cache_dir, model_name)
            os.makedirs(cache_dir, exist_ok=True)
            self.cache_file = os.path.join(cache_dir, f"claim_extraction_cache.json")
            self.get_model_response = GetResponse(cache_file=self.cache_file,
                                                  model_name=model_name,
                                                  max_tokens=1000,
                                                  temperature=0)
            self.system_message = "You are a helpful assistant who can extract verifiable atomic claims from a piece of text. Each atomic fact should be verifiable against reliable external world knowledge (e.g., via Wikipedia)"
        else:
            raise ValueError(f"Unknown llm_backend: {llm_backend}")

        self.spacy_nlp = spacy.load("en_core_web_sm")
        # self.spacy_nlp = spacy.load("en_core_web_sm", disable=["tagger", "ner", "lemmatizer", "attribute_ruler", "tok2vec"])

    def non_qa_scanner_extractor(self, response, cost_estimate_only=False, last_sentence_only=False):
        """
        Given a model output
        - split the response into sentences using spaCy
        - snippet = (context1 = 0-3 sentence) <SOS>Sent<EOS> (context2 = 0-1 sentence)
        - call fact_extractor on each snippet
        """
        sentences = self.get_sentence(response)
        if last_sentence_only:
            sentences = [sentences[-1]]
            print("last_sentence_only=True, only verifying the last sentence:", sentences)

        all_facts_lst = []
        # keep track of token counts
        prompt_tok_cnt, response_tok_cnt = 0, 0

        # new return values
        snippet_lst = []
        fact_lst_lst = []

        for i, sentence in enumerate(sentences):
            if self.model or self.vllm:
                input = response.strip()
                snippet = input.replace(sentence, f"<SOS>{sentence}<EOS>")
            else:
                lead_sent = sentences[0]  # 1st sentence of the para
                context1 = " ".join(sentences[max(0, i - 3):i])
                sentence = f"<SOS>{sentences[i].strip()}<EOS>"
                context2 = " ".join(sentences[i + 1:i + 2])

                # if the para is not long
                if len(sentences) <= 5:
                    snippet = f"{context1.strip()} {sentence.strip()} {context2.strip()}".strip()
                # if the para is long, add lead sentence to context1
                else:
                    snippet = f"{lead_sent.strip()} {context1.strip()} {sentence.strip()} {context2.strip()}".strip()

            snippet_lst.append(snippet)

        tmp_facts_list = []
        if self.llm_backend == "vllm" or self.llm_backend == "matrix":
            tmp_facts_list = self.batched_fact_extractor(snippet_lst)
        else:
            for i in range(len(sentences)):
                # call fact_extractor on each snippet
                facts, prompt_tok_num, response_tok_num = self.fact_extractor(
                    snippet_lst[i],
                    sentences[i].strip(),
                    qa_input=False,
                    cost_estimate_only=cost_estimate_only,
                )

                tmp_facts_list.append(facts)
                # update token counts
                prompt_tok_cnt += prompt_tok_num
                response_tok_cnt += response_tok_num

        for facts in tmp_facts_list:
            if facts == None:
                fact_lst_lst.append([None])
                continue

            # deduplication
            fact_lst = []
            for fact in facts:
                if fact.strip() == "":
                    continue
                # cases where GPT returns its justification
                elif fact.startswith("Note:"):
                    continue
                elif fact not in all_facts_lst:
                    all_facts_lst.append(fact.strip())
                fact_lst.append(fact.strip())
            fact_lst_lst.append(fact_lst)

        # print(f"Returning facts and token counts for the whole response ...")
        return snippet_lst, fact_lst_lst, all_facts_lst, prompt_tok_cnt, response_tok_cnt

    def qa_scanner_extractor(self, question, response, cost_estimate_only=False, last_sentence_only=False):
        """
        Given a model output to a question
        - split the response into sentences using spaCy
        - snippet = question (context1 = 0-3 sentence) <SOS>Sent<EOS> (context2 = 0-1 sentence)
        - call fact_extractor on each snippet
        """
        all_facts_lst = []
        # keep track of token counts
        prompt_tok_cnt, response_tok_cnt = 0, 0
        sentences = self.get_sentence(response)
        if last_sentence_only:
            sentences = [sentences[-1]]
            print("last_sentence_only=True, only verifying the last sentence:", sentences)

        # new return values
        snippet_lst = []
        fact_lst_lst = []
        for i, sentence in enumerate(sentences):
            if self.llm_backend != "commercial":
                input = f"Questions:\n{question.strip()}\nResponse:\n{response.strip()}"
                snippet = input.replace(sentence, f"<SOS>{sentence}<EOS>")
            else:
                context1 = " ".join(sentences[max(0, i - 3):i])
                sentence = f"<SOS>{sentences[i].strip()}<EOS>"
                context2 = " ".join(sentences[i + 1:i + 2])

                snippet = f"Question: {question.strip()}\nResponse: {context1.strip()} {sentence.strip()} {context2.strip()}".strip()
            # new return value
            snippet_lst.append(snippet)

        tmp_facts_list = []
        if self.llm_backend == "vllm" or self.llm_backend == "matrix":
            tmp_facts_list = self.batched_fact_extractor(snippet_lst, sentences)
        else:
            for i in range(len(sentences)):
                # call fact_extractor on each tesnippetxt
                facts, prompt_tok_num, response_tok_num = self.fact_extractor(
                    snippet_lst[i], sentences[i].strip(), qa_input=True, cost_estimate_only=cost_estimate_only
                )
                tmp_facts_list.append(facts)
                # update token counts
                prompt_tok_cnt += prompt_tok_num
                response_tok_cnt += response_tok_num

        for facts in tmp_facts_list:

            if facts == None:
                fact_lst_lst.append([None])
                continue

            # deduplication
            fact_lst = []
            for fact in facts:
                if fact.strip() == "":
                    continue
                # cases where GPT returns its justification
                elif fact.startswith("Note:"):
                    continue
                elif fact not in all_facts_lst:
                    all_facts_lst.append(fact.strip())
                fact_lst.append(fact.strip())
            fact_lst_lst.append(fact_lst)

        return snippet_lst, fact_lst_lst, all_facts_lst, prompt_tok_cnt, response_tok_cnt

    def get_sentence(self, text):
        # use spaCy to split the text into sentences
        return [x.text.strip() for x in self.spacy_nlp(text).sents]

    def get_prompt_template(self, qa_input):
        if qa_input:
            prompt_template = open(os.path.join(os.path.dirname(__file__), "../prompt/extraction_qa_template.txt"), "r").read()
        else:
            prompt_template = open(os.path.join(os.path.dirname(__file__), "../prompt/extraction_non_qa_template.txt"), "r").read()
        return prompt_template

    def batched_fact_extractor(self, snippets, sentences):

        claims = []
        if self.prompt_format == "finetuned":
            formatted_input = [self.alpaca_prompt.format(snippet, "") for snippet in snippets]
        else:
            formatted_input = [
                self.llama_instruct_prompt.format(
                    snippet=snippets[i], sentence=sentences[i]) for i in range(len(sentences)
                )
            ]
        if self.llm_backend == "matrix":
            if self.prompt_format == "finetuned":
                requests = [
                    {"prompt": f_input} for f_input in formatted_input
                ]
            else:
                # use chat format for llama models
                requests = [
                    {
                        "messages": [
                            {
                                "role": "system",
                                "content": "You are a helpful assistant",
                            },
                            {
                                "role": "user",
                                "content": f_input,
                            },
                        ]
                    } for f_input in formatted_input
                ]
            tasks = [
                query_llm.make_request(
                    url='',
                    model=self.model_name,
                    data=request,
                    app_name=self.app_name,
                    max_tokens=500,
                    temperature=0.0,
                    logprobs=False,
                    endpoint_cache=self.endpoint_cache,
                    # stop_token_ids=[128009],
                    # stop=["\n\n"],
                ) for request in requests
            ]
            results = asyncio.run(asyncio.gather(*tasks))
            output_strs = [result['response']['text'][0] for result in results]
        elif self.llm_backend == "vllm":
            if self.prompt_format == "finetuned":
                outputs = self.vllm.generate(
                    formatted_input,
                    self.sampling_params,
                    use_tqdm=False,
                    lora_request=self.lora ,
                )
            else:
                # use chat format for llama models
                requests = [
                    {
                        "messages": [
                            {
                                "role": "system",
                                "content": "You are a helpful assistant",
                            },
                            {
                                "role": "user",
                                "content": f_input,
                            },
                        ]
                    } for f_input in formatted_input
                ]
                outputs = self.vllm.chat(
                    requests, self.sampling_params, use_tqdm=False
                )
            output_strs = [_o.outputs[0].text for _o in outputs]
        else:
            raise ValueError(f"llm_backend={self.llm_backend}, but batched_fact_extractor is used. Check for bug.")

        if self.prompt_format == "finetuned":
            for output_str in output_strs:
                clean_output = output_str.split("### Response:")[-1].strip().replace("</s>", "")
                if not clean_output or "No verifiable claim." in clean_output:
                    claims.append(None)
                else:
                    claims.append( [x.strip() for x in clean_output.split("\n")])
        else:
            for output_str in output_strs:
                clean_output = output_str.split("\n\n")[0].strip().replace("- ", "")
                if not clean_output or "No verifiable claim." in clean_output:
                    claims.append(None)
                else:
                    claims.append([x.strip() for x in clean_output.split("\n")])
        return claims

    def fact_extractor(self, snippet, sentence, qa_input=False, cost_estimate_only=False):
        """
        snippet = (context1) <SOS>sentence<EOS> (context2)
        sentence = the sentence to be focused on
        """

        if self.llm_backend == "unsloth":
            formatted_input = self.alpaca_prompt.format(snippet, "")
            inputs = self.tokenizer(formatted_input, return_tensors="pt").to("cuda")

            outputs = self.model.generate(**inputs, max_new_tokens=1000, use_cache=True, do_sample=False)
            output_str = ' '.join(self.tokenizer.batch_decode(outputs))

            clean_output = output_str.split("### Response:")[-1].strip().replace("</s>", "")
            if not clean_output or "No verifiable claim." in clean_output:
                return None, 0, 0
            claims = [x.strip() for x in clean_output.split("\n")]
            return claims, 0, 0
        elif self.llm_backend == "commercial":
            ### prompting base approach via API call
            prompt_template = self.get_prompt_template(qa_input)  # qa_prompt_temp if qa_input else non_qa_prompt_temp
            prompt_text = prompt_template.format(snippet=snippet, sentence=sentence)
            response, prompt_tok_cnt, response_tok_cnt = self.get_model_response.get_response(self.system_message,
                                                                                              prompt_text,
                                                                                              cost_estimate_only)
            if not response or "No verifiable claim." in response:
                return None, prompt_tok_cnt, response_tok_cnt
            else:
                # remove itemized list
                claims = [x.strip().replace("- ", "") for x in response.split("\n")]
                # remove numbers in the beginning
                claims = [regex.sub(r"^\d+\.?\s", "", x) for x in claims]
                return claims, prompt_tok_cnt, response_tok_cnt
        else:
            raise ValueError(f"llm_backend={self.llm_backend}, but batched_fact_extractor is not used. Check for bug.")
