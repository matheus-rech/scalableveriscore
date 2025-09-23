# Copyright (c) Meta Platforms, Inc. and affiliates.

import argparse
import json
import socket

from quart import Quart, request
import nest_asyncio

nest_asyncio.apply()

from .veriscore import VeriScorer


def find_free_port():
    # https://stackoverflow.com/a/36331860
    with socket.socket() as s:
        s.bind(("", 0))  # Bind to a free port provided by the host.
        return s.getsockname()[1]  # Return the port number assigned.


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./data")
    # parser.add_argument("--output_dir", type=str, default='./outputs')
    parser.add_argument("--cache_dir", type=str, default="./data/cache")
    parser.add_argument("--model_name_extraction", type=str, default="llama3_3_70b")
    parser.add_argument("--model_name_verification", type=str, default="llama3_3_70b")
    parser.add_argument("--label_n", type=int, default=3, choices=[2, 3])
    parser.add_argument("--search_res_num", type=int, default=10)
    parser.add_argument(
        "--extraction_llm_backend",
        type=str,
        choices=["unsloth", "vllm", "matrix", "commercial"],
        default="matrix",
    )
    parser.add_argument(
        "--verification_llm_backend",
        type=str,
        choices=["transformers", "unsloth", "vllm", "matrix", "commercial"],
        default="matrix",
    )
    parser.add_argument(
        "--extraction_prompt_format",
        type=str,
        choices=["finetuned", "few-shot-qa", "few-shot-non-qa"],
        default="few-shot-qa",
    )
    parser.add_argument(
        "--verification_prompt_format",
        type=str,
        choices=["finetuned", "few-shot"],
        default="few-shot",
    )
    parser.add_argument("--matrix_cluster_id", type=str, default=None)
    parser.add_argument("--matrix_rdv_dir", type=str, default=None)
    args = parser.parse_args()

    vs = VeriScorer(
        model_name_extraction=args.model_name_extraction,
        model_name_verification=args.model_name_verification,
        extraction_llm_backend=args.extraction_llm_backend,
        extraction_prompt_format=args.extraction_prompt_format,
        verification_llm_backend=args.verification_llm_backend,
        verification_prompt_format=args.verification_prompt_format,
        data_dir=args.data_dir,
        cache_dir=args.cache_dir,
        label_n=args.label_n,
        search_res_num=args.search_res_num,
        matrix_cluster_id=args.matrix_cluster_id,
        matrix_rdv_dir=args.matrix_rdv_dir,
    )

    app = Quart(__name__)

    @app.route("/veriscore", methods=["POST"])
    async def veriscore():
        if request.method == "POST":
            request_data = await request.get_json()
            question = request_data["question"]
            response = request_data["response"]
            last_sentence_only = bool(
                request_data["last_sentence_only"]
            )  # if "last_sentence_only" in request_data else False
            n_supported, n_all_claims, result = vs.verify(
                question, response, last_sentence_only=last_sentence_only
            )
            response = {
                "n_supported": n_supported,
                "n_all_claims": n_all_claims,
                "verification_results": result,
            }
            return json.dumps(response)
        else:
            return ("", 405)
    port = find_free_port()
    app.run(host="0.0.0.0", port=port)
else: 
    # using hypercorn to launch for better performance (no configurable CLI arguments)
    vs = VeriScorer(
        model_name_extraction="llama3_3_70b",
        model_name_verification="llama3_3_70b",
        extraction_llm_backend="matrix",
        extraction_prompt_format="few-shot-qa",
        verification_llm_backend="matrix",
        verification_prompt_format="few-shot",
        data_dir="./data",
        cache_dir="./data/cache",
        label_n=3,
        search_res_num=10,
        matrix_cluster_id=None,
        matrix_rdv_dir=None,
    )

    app = Quart(__name__)

    @app.route("/veriscore", methods=["POST"])
    async def veriscore():
        if request.method == "POST":
            request_data = await request.get_json()
            question = request_data["question"]
            response = request_data["response"]
            last_sentence_only = bool(
                request_data["last_sentence_only"]
            )  # if "last_sentence_only" in request_data else False
            n_supported, n_all_claims, result = vs.verify(
                question, response, last_sentence_only=last_sentence_only
            )
            response = {
                "n_supported": n_supported,
                "n_all_claims": n_all_claims,
                "verification_results": result,
            }
            return json.dumps(response)
        else:
            return ("", 405)
