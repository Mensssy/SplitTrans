import argparse
import csv
import json
from pathlib import Path
from typing import Any

from run_pipeline_simulator import (
    DEFAULT_CONCURRENCY_SWEEP,
    DEFAULT_INDEX_BYTES,
    DEFAULT_MAX_DECODE_BATCH_SIZE,
    DEFAULT_OUTPUT_LEN,
    DEFAULT_PROMPT_LEN,
    PipelineSimulator,
    parse_int_list,
    parse_split_layers,
    result_to_dict,
)


SCENARIOS = [
    {
        "id": 1,
        "name": "fp16_no_quant",
        "description": "Prefill and decode SP1/SP2 all use fp16 without quantization.",
        "prefill_sp1": ("fp16", 128, 0.0),
        "prefill_sp2": ("fp16", 128, 0.0),
        "decode": ("fp16", 128, 0.0),
    },
    {
        "id": 2,
        "name": "all_int8_g128",
        "description": "Prefill and decode SP1/SP2 all use INT8 group128.",
        "prefill_sp1": ("int8", 128, 0.0),
        "prefill_sp2": ("int8", 128, 0.0),
        "decode": ("int8", 128, 0.0),
    },
    {
        "id": 3,
        "name": "prefill_sp1_int8_g128_sp2_int4_g32_decode_int4_g256",
        "description": "Prefill SP1 INT8 group128, SP2 INT4 group32; decode SP1/SP2 INT4 group256.",
        "prefill_sp1": ("int8", 128, 0.0),
        "prefill_sp2": ("int4", 32, 0.0),
        "decode": ("int4", 256, 0.0),
    },
    {
        "id": 4,
        "name": "prefill_sp1_int8_g128_sp2_int4_g128_keep15_decode_int4_g256_keep1",
        "description": "Prefill SP1 INT8 group128, SP2 INT4 group128 keep15; decode SP1/SP2 INT4 group256 keep1.",
        "prefill_sp1": ("int8", 128, 0.0),
        "prefill_sp2": ("int4", 128, 15.0),
        "decode": ("int4", 256, 1.0),
    },
    {
        "id": 5,
        "name": "prefill_sp1_int8_g128_sp2_int4_g128_decode_int4_pertoken",
        "description": "Prefill SP1 INT8 group128, SP2 INT4 group128; decode SP1/SP2 INT4 per-token.",
        "prefill_sp1": ("int8", 128, 0.0),
        "prefill_sp2": ("int4", 128, 0.0),
        "decode": ("int4", -1, 0.0),
    },
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the five preset split-transfer simulation scenarios.")
    parser.add_argument("--perf-json", required=True)
    parser.add_argument("--split-layers", type=parse_split_layers, default=None)
    parser.add_argument("--sp1-bandwidth-gbps", type=float, required=True)
    parser.add_argument("--sp2-bandwidth-gbps", type=float, required=True)
    parser.add_argument("--prompt-len", type=int, default=DEFAULT_PROMPT_LEN)
    parser.add_argument("--output-len", type=int, default=DEFAULT_OUTPUT_LEN)
    parser.add_argument("--max-decode-batch-size", type=int, default=DEFAULT_MAX_DECODE_BATCH_SIZE)
    parser.add_argument("--concurrency", type=int, default=None)
    parser.add_argument("--concurrency-sweep", type=parse_int_list, default=parse_int_list(DEFAULT_CONCURRENCY_SWEEP))
    parser.add_argument("--num-requests", type=int, default=None)
    parser.add_argument("--request-rate", type=float, default=None)
    parser.add_argument("--index-bytes", type=int, default=DEFAULT_INDEX_BYTES)
    parser.add_argument("--ignore-qdq-time", action="store_true")
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--summary-csv", default=None)
    parser.add_argument("--summary-only", action="store_true")
    return parser


def load_perf(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def validate_split_layers(perf: dict[str, Any], split_layers: tuple[int, int] | None) -> None:
    if split_layers is None:
        return
    perf_layers = tuple(perf.get("model_info", {}).get("split_layers", ()))
    if perf_layers and perf_layers != split_layers:
        raise ValueError(f"perf json split layers {perf_layers} do not match --split-layers {split_layers}")


def build_simulator(args: argparse.Namespace, perf: dict[str, Any], scenario: dict[str, Any]) -> PipelineSimulator:
    prefill_sp1_dtype, prefill_sp1_group, prefill_sp1_keep = scenario["prefill_sp1"]
    prefill_sp2_dtype, prefill_sp2_group, prefill_sp2_keep = scenario["prefill_sp2"]
    decode_dtype, decode_group, decode_keep = scenario["decode"]
    return PipelineSimulator(
        perf=perf,
        prompt_len=args.prompt_len,
        output_len=args.output_len,
        sp1_bandwidth_gbps=args.sp1_bandwidth_gbps,
        sp2_bandwidth_gbps=args.sp2_bandwidth_gbps,
        max_decode_batch_size=args.max_decode_batch_size,
        prefill_sp1_transfer_dtype=prefill_sp1_dtype,
        prefill_sp1_group_size=prefill_sp1_group,
        prefill_sp1_mixed_keep_percent=prefill_sp1_keep,
        prefill_sp2_transfer_dtype=prefill_sp2_dtype,
        prefill_sp2_group_size=prefill_sp2_group,
        prefill_sp2_mixed_keep_percent=prefill_sp2_keep,
        decode_transfer_dtype=decode_dtype,
        decode_group_size=decode_group,
        decode_mixed_keep_percent=decode_keep,
        index_bytes=args.index_bytes,
        ignore_qdq_time=args.ignore_qdq_time,
    )


def run_workload(simulator: PipelineSimulator, args: argparse.Namespace):
    if (args.num_requests is None) != (args.request_rate is None):
        raise ValueError("--num-requests and --request-rate must be provided together")
    if args.num_requests is not None:
        if args.concurrency is not None:
            raise ValueError("--concurrency cannot be used with --num-requests/--request-rate")
        return [simulator.run_open_loop(num_requests=args.num_requests, request_rate=args.request_rate)]
    concurrencies = [args.concurrency] if args.concurrency is not None else args.concurrency_sweep
    return [simulator.run(concurrency) for concurrency in concurrencies]


def summarize_result(scenario: dict[str, Any], result) -> dict[str, Any]:
    metrics = result.metrics
    return {
        "scenario_id": scenario["id"],
        "scenario_name": scenario["name"],
        "prefill_sp1": format_quant_spec(scenario["prefill_sp1"]),
        "prefill_sp2": format_quant_spec(scenario["prefill_sp2"]),
        "decode_sp1": format_quant_spec(scenario["decode"]),
        "decode_sp2": format_quant_spec(scenario["decode"]),
        "workload": result.config["workload"],
        "concurrency": result.concurrency,
        "num_requests": result.num_requests,
        "request_rate": result.request_rate,
        "mean_e2e_latency_ms": metrics["e2e_mean_ms"],
        "mean_ttft_ms": metrics["ttft_mean_ms"],
        "mean_tpot_ms": metrics["tpot_mean_ms"],
        "qdq_time_share": metrics["qdq_time_share"],
        "communication_time_share": metrics["communication_time_share"],
        "bottleneck_resource": metrics["bottleneck_resource"],
    }


def format_quant_spec(spec: tuple[str, int, float]) -> str:
    dtype, group_size, keep_percent = spec
    group = "pertoken" if group_size == -1 else f"g{group_size}"
    if dtype in {"fp16", "float16", "bf16", "bfloat16"}:
        return dtype
    return f"{dtype}_{group}_keep{keep_percent:g}"


def write_summary_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = build_parser().parse_args()
    perf = load_perf(args.perf_json)
    validate_split_layers(perf, args.split_layers)

    summary_rows = []
    detailed_results = []
    for scenario in SCENARIOS:
        simulator = build_simulator(args, perf, scenario)
        results = run_workload(simulator, args)
        for result in results:
            summary_rows.append(summarize_result(scenario, result))
            detailed = result_to_dict(result)
            detailed["scenario_id"] = scenario["id"]
            detailed["scenario_name"] = scenario["name"]
            detailed["scenario_description"] = scenario["description"]
            detailed_results.append(detailed)

    output = {"summary": summary_rows} if args.summary_only else {"summary": summary_rows, "results": detailed_results}
    text = json.dumps(output, indent=2)
    print(text)

    if args.output_json is not None:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text + "\n", encoding="utf-8")
    if args.summary_csv is not None:
        write_summary_csv(args.summary_csv, summary_rows)


if __name__ == "__main__":
    main()
