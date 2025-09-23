# Copyright (c) Meta Platforms, Inc. and affiliates.

import json
from fire import Fire
domain2median = {
    "longfact": 55,
    "fava": 49,
    "alpaca_eval": 31,
    "biography": 43,
}
def main(path, domain="longfact"):
    precs = []
    recs = []
    f1s = []
    print(f"domain={domain}, filepath={path}")
    with open(path) as fp:
        for line_num, line in enumerate(fp):
            # if line_num in [2, 6, 8 ,46]:
            #     print("skipping", line_num)
            #     continue
            dict_item = json.loads(line)
            n_total = len(dict_item['all_claims'])
            n_sup = 0
            if not dict_item['claim_search_results']:
                n_sup = 0
            else:
                for claim_veri_res in dict_item['claim_verification_result']:
                    if claim_veri_res['verification_result'] == "supported":
                        n_sup += 1
            prec = n_sup / n_total if n_total else 0.0
            rec = min(n_sup / domain2median[domain], 1)
            recs.append(rec)
            precs.append(prec)
            f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    prec = sum(precs) / len(precs) * 100 if precs else 0.0
    rec = sum(recs) / len(recs) * 100 if recs else 0.0
    f1 = sum(f1s) / len(f1s) * 100 if f1s else 0.0
    print(f"total items: {len(f1s)}, precision: {prec:.2f}, recall (K={domain2median[domain]}): {rec:.2f}, f1: {f1:.2f}")
if __name__ == '__main__':
    Fire(main)

