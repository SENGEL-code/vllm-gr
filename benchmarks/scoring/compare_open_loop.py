# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Validate paired open-loop traces and summarize native scoring comparisons."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean


def score_audit(native, score):
    a = native.get("sampled_scores", {})
    b = score.get("sampled_scores", {})
    errors: list[float] = []
    margins: list[tuple[float, bool]] = []
    for qid in a.keys() & b.keys():
        values = a[qid]
        predicted = b[qid]
        if values.keys() != predicted.keys():
            raise ValueError(f"Candidate mismatch in sampled bundle {qid}")
        errors.extend(abs(val - predicted[idx]) for idx, val in values.items())
        top = native["ranks"][qid]
        margin = values[str(top[0])] - values[str(top[1])]
        agrees = top[0] == score["ranks"][qid][0]
        margins.append((margin, agrees))
    if not errors:
        return None
    errors.sort()
    return {
        "matched_requests": len(errors),
        "absolute_error_mean": fmean(errors),
        "absolute_error_p99": errors[int(0.99 * (len(errors) - 1))],
        "absolute_error_max": errors[-1],
        "native_top1_ties": sum(margin == 0 for margin, _ in margins),
        "native_top1_margin_at_most_0_125": sum(margin <= 0.125 for margin, _ in margins),
        "top1_disagreements": sum(not agrees for _, agrees in margins),
        "top1_disagreements_above_0_125": sum(
            not agrees and margin > 0.125 for margin, agrees in margins
        ),
    }


def workload_capacity(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["workload"], row["reuse_target"])].append(row)
    capacity = []
    for (workload, reuse), trials in groups.items():
        entry = {"workload": workload, "reuse_target": reuse}
        for mode in ("score", "native"):
            rates = [trial[mode] for trial in trials if "request_completed_per_s" in trial[mode]]
            entry[mode] = {
                "peak_measured_requests_per_s": max(
                    (r["request_completed_per_s"] for r in rates), default=None
                ),
                "max_requests_per_s_with_bundle_p99_slo": {
                    str(slo): max(
                        (
                            r["request_completed_per_s"]
                            for r in rates
                            if r["query_ms"]["p99"] is not None and r["query_ms"]["p99"] <= slo
                        ),
                        default=None,
                    )
                    for slo in (60, 100)
                },
            }
        capacity.append(entry)
    return capacity


def compare(native, score):
    for key in (
        "model",
        "model_kind",
        "gpu",
        "max_model_len",
        "max_num_batched_tokens",
        "max_num_seqs",
        "kv_requested_bytes",
    ):
        if native[key] != score[key]:
            raise ValueError(f"Baseline and treatment differ in {key}")
    if (native["mode"], score["mode"]) != ("native", "score"):
        raise ValueError("Expected native then scoring results")

    def row_key(item):
        return (item["workload"], item["load"], item["reuse_target"])

    scores = {row_key(item): item for item in score["trials"]}
    rows = []
    for left in native["trials"]:
        right = scores.get(row_key(left))
        if right is None:
            continue
        if left["input_sha256"] != right["input_sha256"]:
            raise ValueError(f"Workload mismatch for {row_key(left)}")
        common = left["ranks"].keys() & right["ranks"].keys()
        ranks = [(left["ranks"][i], right["ranks"][i]) for i in common]
        top1 = fmean(a[0] == b[0] for a, b in ranks) if ranks else None
        top5_overlap = fmean(len(set(a) & set(b)) / 5 for a, b in ranks) if ranks else None
        top5_exact = fmean(a == b for a, b in ranks) if ranks else None

        rows.append(
            {
                "workload": left["workload"],
                "load": left["load"],
                "reuse_target": left["reuse_target"],
                "offer_qps": left["rate"],
                "observed_offered_qps": left["offered_qps"],
                "offered_requests_per_s": left.get("request_offered_per_s"),
                "actual_revisit_fraction": left["actual_revisit_fraction"],
                "input_sha256": left["input_sha256"],
                "native": {k: v for k, v in left.items() if k not in {"ranks", "sampled_scores"}},
                "score": {k: v for k, v in right.items() if k not in {"ranks", "sampled_scores"}},
                "ranks": {
                    "paired_queries": len(common),
                    "top1": top1,
                    "top5_overlap": top5_overlap,
                    "top5_exact_order": top5_exact,
                    "score_audit": score_audit(left, right),
                },
            }
        )
    return {
        "model": score["model"],
        "model_kind": score["model_kind"],
        "native_setup": {k: v for k, v in native.items() if k != "trials"},
        "scoring_setup": {k: v for k, v in score.items() if k != "trials"},
        "comparisons": rows,
        "workload_capacity": workload_capacity(rows),
    }


def fmt(x):
    return "—" if x is None else f"{x:.2f}"


def print_table(reports):
    for report in reports:
        print(report["model_kind"], report["model"])
        for row in report["comparisons"]:
            a, b = row["native"], row["score"]
            if "request_ms" in a and "request_ms" in b:
                print(
                    row["workload"],
                    f"load={row['load']}",
                    f"reuse={row['reuse_target']}",
                    f"offered={fmt(row['offered_requests_per_s'])} Requests/s",
                    f"Scoring / Generate p99 ms={fmt(b['request_ms']['p99'])}/"
                    f"{fmt(a['request_ms']['p99'])}",
                    f"Scoring / Generate Requests/s={fmt(b['request_completed_per_s'])}/"
                    f"{fmt(a['request_completed_per_s'])}",
                )
                continue
            print(
                row["workload"],
                row["load"],
                row["reuse_target"],
                fmt(row["offer_qps"]),
                "throughput",
                fmt(a["completed_qps"]),
                fmt(b["completed_qps"]),
                "p99",
                fmt(a["query_ms"]["p99"]),
                fmt(b["query_ms"]["p99"]),
                "hit",
                fmt(a["cache"]["prefix_token_reuse_fraction"]),
                fmt(b["cache"]["prefix_token_reuse_fraction"]),
                "top1",
                fmt(row["ranks"]["top1"]),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", nargs=2, action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = [compare(json.loads(a.read_text()), json.loads(b.read_text())) for a, b in args.pair]
    args.output.write_text(json.dumps(reports, indent=2, allow_nan=False))
    print_table(reports)
