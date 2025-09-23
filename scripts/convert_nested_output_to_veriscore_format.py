# Copyright (c) Meta Platforms, Inc. and affiliates.

import json
import re
from fire import Fire
from pathlib import Path
from typing import Literal


def extract_final_answer_loose(response):
    thoughts, sep, answer = response.rpartition('</think>')
    if not sep:
        return response
    answer = answer.replace("<answer>", "").replace("</answer>", "")
    return answer.strip()

def extract_final_answer(response):
    response = response.strip()
    # Define the pattern
    pattern = r'^\s*(<think>\s*)?[\s\S]*?\s*</think>\s*<answer>\s*([\s\S]*?)\s*</answer>\s*$'
    match = re.match(pattern, response, re.DOTALL)
    if match:
        answers = re.findall(r'<answer>\s*(.*?)\s*</answer>', response, re.DOTALL)
        if len(answers) != 1:
            return None
        return answers[0].strip()
    return None


def main(src_path, tgt_path, model_name="no_model", format_check: Literal["strict", "loose", "none"]="strict", illegal_format_behavior: Literal["skip", "empty", "raw"]="raw"):
    # illegal_format_behavior: when an answer does not follow the format,
    # skip: skip this example (e.g. for synthetic data generation)
    # empty: return empty string as response (e.g. for evaluation)
    # raw: use the entire raw response as response
    illegal = illegal_prompts = 0
    assert Path(src_path).exists()
    assert not Path(tgt_path).exists()
    key = "question"
    if "alpaca_eval" in src_path:
        key = "instruction"
    elif "biography" in src_path:
        key = "input"
    elif "longfact" in src_path:
        key = "question"
    elif "fava" in src_path:
        key = "query"
    with open(tgt_path, "w") as out_fp, open(src_path) as in_fp:
        for line in in_fp:
            data = json.loads(line)
            if "raw" in data:
                out_fp.write(json.dumps({"question": data["raw"].get("query", data["raw"][key]), "response": data["generation"], "model": str(Path(src_path).parent.parent.parent.name), "prompt_source": str(Path(src_path).stem)}) + "\n")
            elif "query" in data:
                out_fp.write(json.dumps({"question": data["query"], "response": data["generation"], "model": str(Path(src_path).parent.parent.parent.name), "prompt_source": str(Path(src_path).stem)}) + "\n")
            elif "choices" in data:
                response = data["choices"][0]["message"]["content"]
                if format_check == "strict":
                    final_answer = extract_final_answer(response)
                elif format_check == "loose":
                    final_answer = extract_final_answer_loose(response)
                else:
                    final_answer = response
                out_fp.write(json.dumps({
                    "question": data["prompt"],
                    "response": final_answer,
                    "model": model_name,
                    "prompt_source": str(Path(src_path).stem)
                }) + "\n")
            elif "prompt" in data:
                if "response" in data:
                    response = data["response"]["text"]
                    if format_check == "strict":
                        final_answer = extract_final_answer(response)
                    elif format_check == "loose":
                        final_answer = extract_final_answer_loose(response)
                    else:
                        final_answer = response
                    if not final_answer:
                        illegal += 1
                        illegal_prompts += 1
                        if illegal_format_behavior == "skip":
                            continue
                        elif illegal_format_behavior == "empty":
                            final_answer = ""
                        elif illegal_format_behavior == "raw":
                            final_answer = response
                    out_fp.write(json.dumps({
                        "question": data["prompt"],
                        "response": final_answer,
                        "raw_response": response["text"],
                        "model": model_name,
                        "prompt_source": str(Path(src_path).stem)
                    }) + "\n")
                elif "responses" in data:
                    local_illegal = 0
                    for response in data["responses"]:
                        if format_check == "strict":
                            final_answer = extract_final_answer(response["text"])
                        elif format_check == "loose":
                            final_answer = extract_final_answer_loose(response["text"])
                        else:
                            final_answer = response
                        if not final_answer:
                            local_illegal += 1
                            if illegal_format_behavior == "skip":
                                continue
                            elif illegal_format_behavior == "empty":
                                final_answer = ""
                            elif illegal_format_behavior == "raw":
                                final_answer = response["text"]
                        out_fp.write(json.dumps({
                            "question": data["prompt"],
                            "response": final_answer,
                            "raw_response": response["text"],
                            "model": model_name,
                            "prompt_source": str(Path(src_path).stem)
                        }) + "\n")
                    if local_illegal > 0:
                        illegal += local_illegal
                        illegal_prompts += 1
                else:
                    raise ValueError(f"Neither response or responses field is present in {data}")
            elif "question" in data:
                if "response" in data:
                    response = data["response"]["text"]
                    if format_check == "strict":
                        final_answer = extract_final_answer(response)
                    elif format_check == "loose":
                        final_answer = extract_final_answer_loose(response)
                    else:
                        final_answer = response
                    if not final_answer:
                        illegal += 1
                        illegal_prompts += 1
                        if illegal_format_behavior == "skip":
                            continue
                        elif illegal_format_behavior == "empty":
                            final_answer = ""
                        elif illegal_format_behavior == "raw":
                            final_answer = response
                    out_fp.write(json.dumps({
                        "question": data["prompt"],
                        "response": final_answer,
                        "raw_response": response["text"],
                        "model": model_name,
                        "prompt_source": str(Path(src_path).stem)
                    }) + "\n")
                elif "responses" in data:
                    local_illegal = 0
                    for response in data["responses"]:
                        if format_check == "strict":
                            final_answer = extract_final_answer(response["text"])
                        elif format_check == "loose":
                            final_answer = extract_final_answer_loose(response["text"])
                        else:
                            final_answer = response
                        if not final_answer:
                            local_illegal += 1
                            if illegal_format_behavior == "skip":
                                continue
                            elif illegal_format_behavior == "empty":
                                final_answer = ""
                            elif illegal_format_behavior == "raw":
                                final_answer = response["text"]
                        out_fp.write(json.dumps({
                            "question": data["question"],
                            "response": final_answer,
                            "raw_response": response["text"],
                            "model": model_name,
                            "prompt_source": str(Path(src_path).stem)
                        }) + "\n")
                    if local_illegal > 0:
                        illegal += local_illegal
                        illegal_prompts += 1
                else:
                    raise ValueError(f"Neither response or responses field is present in {data}")
            else:
                out_fp.write(json.dumps({"question": data["question"], "response": data["generation"], "model": str(Path(src_path).parent.parent.parent.name), "prompt_source": str(Path(src_path).stem)}) + "\n")

    if illegal > 0:
        print(f"{illegal} illegal responses for {illegal_prompts} prompts due to answer format check! illegal_format_behavior={illegal_format_behavior}")


if __name__ == '__main__':
    Fire(main)
