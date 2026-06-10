import argparse
import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


DEFAULT_PROMPT_LEN = 8192
DEFAULT_OUTPUT_LEN = 4096
DEFAULT_MAX_DECODE_BATCH_SIZE = 32
DEFAULT_CONCURRENCY_SWEEP = "32"
DEFAULT_PREFILL_SP1_TRANSFER_DTYPE = "int8"
DEFAULT_PREFILL_SP1_GROUP_SIZE = 128
DEFAULT_PREFILL_SP1_MIXED_KEEP_PERCENT = 0.0

DEFAULT_PREFILL_SP2_TRANSFER_DTYPE = "int8"
DEFAULT_PREFILL_SP2_GROUP_SIZE = 128
DEFAULT_PREFILL_SP2_MIXED_KEEP_PERCENT = 0.0

DEFAULT_DECODE_TRANSFER_DTYPE = "int8"
DEFAULT_DECODE_GROUP_SIZE = 128
DEFAULT_DECODE_MIXED_KEEP_PERCENT = 0.0
DEFAULT_INDEX_BYTES = 2


@dataclass(frozen=True)
class QuantSpec:
    transfer_dtype: str
    group_size: int
    mixed_keep_percent: float = 0.0


def spec_to_dict(spec: QuantSpec) -> dict[str, Any]:
    return {
        "transfer_dtype": spec.transfer_dtype,
        "group_size": spec.group_size,
        "mixed_keep_percent": spec.mixed_keep_percent,
    }


@dataclass
class Resource:
    name: str
    available_ms: float = 0.0
    busy_ms: float = 0.0

    def schedule(self, earliest_ms: float, duration_ms: float) -> float:
        start_ms = max(earliest_ms, self.available_ms)
        end_ms = start_ms + duration_ms
        self.available_ms = end_ms
        self.busy_ms += duration_ms
        return end_ms


@dataclass
class RequestState:
    request_id: int
    arrival_ms: float = 0.0
    decode_ready_ms: float = 0.0
    generated_tokens: int = 0
    ttft_ms: float | None = None
    finish_ms: float = 0.0


@dataclass
class SimulationResult:
    concurrency: int | None
    num_requests: int
    request_rate: float | None
    metrics: dict[str, float]
    resources: dict[str, dict[str, float]]
    config: dict[str, Any]


@dataclass
class PipelineSimulator:
    perf: dict[str, Any]
    prompt_len: int
    output_len: int
    sp1_bandwidth_gbps: float
    sp2_bandwidth_gbps: float
    max_decode_batch_size: int
    prefill_sp1_transfer_dtype: str = DEFAULT_PREFILL_SP1_TRANSFER_DTYPE
    prefill_sp1_group_size: int = DEFAULT_PREFILL_SP1_GROUP_SIZE
    prefill_sp1_mixed_keep_percent: float = DEFAULT_PREFILL_SP1_MIXED_KEEP_PERCENT
    prefill_sp2_transfer_dtype: str = DEFAULT_PREFILL_SP2_TRANSFER_DTYPE
    prefill_sp2_group_size: int = DEFAULT_PREFILL_SP2_GROUP_SIZE
    prefill_sp2_mixed_keep_percent: float = DEFAULT_PREFILL_SP2_MIXED_KEEP_PERCENT
    decode_transfer_dtype: str = DEFAULT_DECODE_TRANSFER_DTYPE
    decode_group_size: int = DEFAULT_DECODE_GROUP_SIZE
    decode_mixed_keep_percent: float = DEFAULT_DECODE_MIXED_KEEP_PERCENT
    index_bytes: int = DEFAULT_INDEX_BYTES
    ignore_qdq_time: bool = False
    resources: dict[str, Resource] = field(init=False)
    qdq_busy_ms: float = field(init=False, default=0.0)
    communication_busy_ms: float = field(init=False, default=0.0)

    def __post_init__(self) -> None:
        self.hidden_size = int(self.perf["model_info"]["hidden_size"])
        self.benchmark_input_len = int(self.perf["model_info"].get("input_length", self.prompt_len))
        self.prefill_timing_ms = self.perf["prefill_timing_ms"]
        self.decode_batch_timing_ms = self.perf["decode_batch_timing_ms"]
        self.quant_timing_ms = self.perf.get("quant_timing_ms", {})
        self._validate_config()
        self.reset_resources()

    def _validate_config(self) -> None:
        if self.prompt_len <= 0 or self.output_len <= 0:
            raise ValueError("prompt_len and output_len must be positive")
        if self.max_decode_batch_size <= 0:
            raise ValueError("max_decode_batch_size must be positive")
        if self.sp1_bandwidth_gbps <= 0.0 or self.sp2_bandwidth_gbps <= 0.0:
            raise ValueError("bandwidth must be positive")
        if self.index_bytes <= 0:
            raise ValueError("index_bytes must be positive")
        self._validate_quant_spec(self.prefill_sp1_spec())
        self._validate_quant_spec(self.prefill_sp2_spec())
        self._validate_quant_spec(self.decode_spec())

    def _validate_quant_spec(self, spec: QuantSpec) -> None:
        if spec.transfer_dtype not in {"fp16", "float16", "bf16", "bfloat16", "int8", "int4"}:
            raise ValueError(f"unsupported transfer dtype: {spec.transfer_dtype}")
        if spec.group_size != -1 and spec.group_size <= 0:
            raise ValueError("group_size must be -1 or positive")
        if spec.group_size > 0 and self.hidden_size % spec.group_size != 0:
            raise ValueError(f"hidden size {self.hidden_size} must be divisible by group_size={spec.group_size}")
        if spec.mixed_keep_percent < 0.0 or spec.mixed_keep_percent > 100.0:
            raise ValueError("mixed_keep_percent must be between 0 and 100")
        if spec.mixed_keep_percent > 0.0 and spec.transfer_dtype != "int4":
            raise ValueError("mixed precision transfer is only modeled for int4")

    def reset_resources(self) -> None:
        self.resources = {
            "gpu0": Resource("gpu0"),
            "link0": Resource("link0"),
            "gpu1": Resource("gpu1"),
            "link1": Resource("link1"),
            "gpu2": Resource("gpu2"),
        }
        self.qdq_busy_ms = 0.0
        self.communication_busy_ms = 0.0

    def _prefill_model_timing(self) -> dict[str, float]:
        scale = self.prompt_len / self.benchmark_input_len
        return {key: float(value) * scale for key, value in self.prefill_timing_ms.items()}

    def _decode_model_timing(self, batch_size: int) -> dict[str, float]:
        available = sorted(int(key) for key in self.decode_batch_timing_ms)
        for candidate in available:
            if candidate >= batch_size:
                return self.decode_batch_timing_ms[str(candidate)]
        raise ValueError(
            f"decode batch size {batch_size} exceeds largest measured batch size {available[-1]}"
        )

    def prefill_sp1_spec(self) -> QuantSpec:
        return QuantSpec(
            self.prefill_sp1_transfer_dtype,
            self.prefill_sp1_group_size,
            self.prefill_sp1_mixed_keep_percent,
        )

    def prefill_sp2_spec(self) -> QuantSpec:
        return QuantSpec(
            self.prefill_sp2_transfer_dtype,
            self.prefill_sp2_group_size,
            self.prefill_sp2_mixed_keep_percent,
        )

    def decode_spec(self) -> QuantSpec:
        return QuantSpec(self.decode_transfer_dtype, self.decode_group_size, self.decode_mixed_keep_percent)

    @staticmethod
    def _dtype_bytes(spec: QuantSpec) -> float:
        if spec.transfer_dtype in {"fp16", "float16", "bf16", "bfloat16"}:
            return 2.0
        if spec.transfer_dtype == "int8":
            return 1.0
        if spec.transfer_dtype == "int4":
            return 0.5
        raise ValueError(f"unsupported transfer dtype: {spec.transfer_dtype}")

    def transfer_payload_bytes(self, token_vectors: int, spec: QuantSpec) -> float:
        if token_vectors <= 0:
            return 0.0
        elements = token_vectors * self.hidden_size
        if spec.transfer_dtype in {"fp16", "float16", "bf16", "bfloat16"}:
            return elements * 2.0

        quantized_bytes = elements * self._dtype_bytes(spec)
        groups_per_token = 1 if spec.group_size == -1 else self.hidden_size // spec.group_size
        scale_bytes = token_vectors * groups_per_token * 2.0
        mixed_bytes = 0.0
        if spec.mixed_keep_percent > 0.0:
            keep_count = math.ceil(self.hidden_size * spec.mixed_keep_percent / 100.0)
            mixed_bytes = token_vectors * keep_count * (2.0 + self.index_bytes)
        return quantized_bytes + scale_bytes + mixed_bytes

    @staticmethod
    def transfer_ms(payload_bytes: float, bandwidth_gbps: float) -> float:
        bytes_per_ms = bandwidth_gbps * 1_000_000_000.0 / 8.0 / 1000.0
        return payload_bytes / bytes_per_ms

    @staticmethod
    def _quant_key(spec: QuantSpec) -> str:
        if spec.transfer_dtype == "int8":
            return f"int8_g{spec.group_size}_keep0"
        return f"int4_g{spec.group_size}_keep{spec.mixed_keep_percent:g}"

    def qdq_ms(self, token_vectors: int, spec: QuantSpec) -> tuple[float, float]:
        if self.ignore_qdq_time:
            return 0.0, 0.0
        if spec.transfer_dtype in {"fp16", "float16", "bf16", "bfloat16"}:
            return 0.0, 0.0
        key = self._quant_key(spec)
        if key not in self.quant_timing_ms:
            raise ValueError(f"missing quant timing config in perf json: {key}")
        timing = self.quant_timing_ms[key]
        return (
            float(timing["quantize_ms_per_token_vector"]) * token_vectors,
            float(timing["dequantize_ms_per_token_vector"]) * token_vectors,
        )

    def schedule_pipeline(
        self,
        earliest_ms: float,
        model_timing: dict[str, float],
        token_vectors: int,
        *,
        sp1_spec: QuantSpec,
        sp2_spec: QuantSpec,
    ) -> float:
        sp1_quant_ms, sp1_dequant_ms = self.qdq_ms(token_vectors, sp1_spec)
        sp2_quant_ms, sp2_dequant_ms = self.qdq_ms(token_vectors, sp2_spec)
        sp1_payload_bytes = self.transfer_payload_bytes(token_vectors, sp1_spec)
        sp2_payload_bytes = self.transfer_payload_bytes(token_vectors, sp2_spec)
        link0_ms = self.transfer_ms(sp1_payload_bytes, self.sp1_bandwidth_gbps)
        link1_ms = self.transfer_ms(sp2_payload_bytes, self.sp2_bandwidth_gbps)
        self.qdq_busy_ms += sp1_quant_ms + sp1_dequant_ms + sp2_quant_ms + sp2_dequant_ms
        self.communication_busy_ms += link0_ms + link1_ms

        t = self.resources["gpu0"].schedule(earliest_ms, float(model_timing["first_segment_ms"]) + sp1_quant_ms)
        t = self.resources["link0"].schedule(t, link0_ms)
        t = self.resources["gpu1"].schedule(
            t,
            sp1_dequant_ms + float(model_timing["middle_segment_ms"]) + sp2_quant_ms,
        )
        t = self.resources["link1"].schedule(t, link1_ms)
        t = self.resources["gpu2"].schedule(t, sp2_dequant_ms + float(model_timing["tail_segment_ms"]))
        return t

    def run_arrivals(
        self,
        arrival_times_ms: list[float],
        *,
        concurrency: int | None = None,
        request_rate: float | None = None,
    ) -> SimulationResult:
        if not arrival_times_ms:
            raise ValueError("arrival_times_ms must not be empty")
        self.reset_resources()
        requests = [RequestState(request_id=i, arrival_ms=arrival_ms) for i, arrival_ms in enumerate(arrival_times_ms)]
        prefill_timing = self._prefill_model_timing()
        prefill_sp1_spec = self.prefill_sp1_spec()
        prefill_sp2_spec = self.prefill_sp2_spec()
        decode_spec = self.decode_spec()

        for request in requests:
            request.decode_ready_ms = self.schedule_pipeline(
                request.arrival_ms,
                prefill_timing,
                self.prompt_len,
                sp1_spec=prefill_sp1_spec,
                sp2_spec=prefill_sp2_spec,
            )

        while True:
            active = [request for request in requests if request.generated_tokens < self.output_len]
            if not active:
                break
            active.sort(key=lambda item: (item.decode_ready_ms, item.request_id))
            batch = active[: self.max_decode_batch_size]
            batch_size = len(batch)
            earliest_ms = max(request.decode_ready_ms for request in batch)
            timing = self._decode_model_timing(batch_size)
            done_ms = self.schedule_pipeline(
                earliest_ms,
                timing,
                batch_size,
                sp1_spec=decode_spec,
                sp2_spec=decode_spec,
            )
            for request in batch:
                request.generated_tokens += 1
                request.decode_ready_ms = done_ms
                if request.generated_tokens == 1:
                    request.ttft_ms = done_ms - request.arrival_ms
                if request.generated_tokens == self.output_len:
                    request.finish_ms = done_ms

        makespan_ms = max(request.finish_ms for request in requests)
        metrics = build_metrics(requests, makespan_ms, self.output_len)
        resources = {
            name: {
                "busy_ms": resource.busy_ms,
                "available_ms": resource.available_ms,
                "utilization": resource.busy_ms / makespan_ms if makespan_ms > 0.0 else 0.0,
            }
            for name, resource in self.resources.items()
        }
        bottleneck = max(resources.items(), key=lambda item: item[1]["utilization"])[0]
        metrics["bottleneck_resource"] = bottleneck
        metrics["makespan_ms"] = makespan_ms
        metrics["qdq_time_share"] = self.qdq_busy_ms / makespan_ms if makespan_ms > 0.0 else 0.0
        metrics["communication_time_share"] = self.communication_busy_ms / makespan_ms if makespan_ms > 0.0 else 0.0
        return SimulationResult(
            concurrency=concurrency,
            num_requests=len(requests),
            request_rate=request_rate,
            metrics=metrics,
            resources=resources,
            config={
                "workload": "open_loop" if request_rate is not None else "burst",
                "prompt_len": self.prompt_len,
                "output_len": self.output_len,
                "max_decode_batch_size": self.max_decode_batch_size,
                "sp1_bandwidth_gbps": self.sp1_bandwidth_gbps,
                "sp2_bandwidth_gbps": self.sp2_bandwidth_gbps,
                "prefill_sp1_quant": spec_to_dict(prefill_sp1_spec),
                "prefill_sp2_quant": spec_to_dict(prefill_sp2_spec),
                "decode_sp1_quant": spec_to_dict(decode_spec),
                "decode_sp2_quant": spec_to_dict(decode_spec),
                "ignore_qdq_time": self.ignore_qdq_time,
                "hidden_size": self.hidden_size,
            },
        )

    def run(self, concurrency: int) -> SimulationResult:
        if concurrency <= 0:
            raise ValueError("concurrency must be positive")
        return self.run_arrivals([0.0 for _ in range(concurrency)], concurrency=concurrency)

    def run_open_loop(self, *, num_requests: int, request_rate: float) -> SimulationResult:
        if num_requests <= 0:
            raise ValueError("num_requests must be positive")
        if request_rate <= 0.0:
            raise ValueError("request_rate must be positive")
        interval_ms = 1000.0 / request_rate
        arrivals = [request_id * interval_ms for request_id in range(num_requests)]
        return self.run_arrivals(arrivals, request_rate=request_rate)


def percentile(values: list[float], pct: float) -> float:
    if not values:
        raise ValueError("cannot compute percentile for an empty list")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * pct / 100.0
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return ordered[lower]
    weight = rank - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def mean(values: list[float]) -> float:
    if not values:
        raise ValueError("cannot average an empty list")
    return sum(values) / len(values)


def build_metrics(requests: list[RequestState], makespan_ms: float, output_len: int) -> dict[str, float]:
    e2e = [request.finish_ms - request.arrival_ms for request in requests]
    ttft = [request.ttft_ms for request in requests if request.ttft_ms is not None]
    if len(ttft) != len(requests):
        raise RuntimeError("missing TTFT for at least one request")
    if output_len > 1:
        tpot = [
            ((request.finish_ms - request.arrival_ms) - request.ttft_ms) / (output_len - 1)
            for request in requests
            if request.ttft_ms is not None
        ]
    else:
        tpot = [0.0 for _ in requests]
    return {
        "e2e_mean_ms": mean(e2e),
        "e2e_p50_ms": percentile(e2e, 50),
        "e2e_p90_ms": percentile(e2e, 90),
        "e2e_p95_ms": percentile(e2e, 95),
        "e2e_p99_ms": percentile(e2e, 99),
        "ttft_mean_ms": mean(ttft),
        "ttft_p50_ms": percentile(ttft, 50),
        "ttft_p95_ms": percentile(ttft, 95),
        "tpot_mean_ms": mean(tpot),
        "tpot_p50_ms": percentile(tpot, 50),
        "tpot_p95_ms": percentile(tpot, 95),
        "request_throughput_per_s": len(requests) / (makespan_ms / 1000.0),
        "output_token_throughput_per_s": (len(requests) * output_len) / (makespan_ms / 1000.0),
    }


def parse_int_list(value: str) -> list[int]:
    items = [item.strip() for item in value.split(",") if item.strip()]
    if not items:
        raise argparse.ArgumentTypeError("expected a comma-separated integer list")
    return [int(item) for item in items]


def parse_split_layers(value: str) -> tuple[int, int]:
    stripped = value.strip().strip("()[]")
    parts = [part.strip() for part in stripped.split(",") if part.strip()]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("split layers must look like '(5,33)'")
    first, second = int(parts[0]), int(parts[1])
    if first >= second:
        raise argparse.ArgumentTypeError("first split layer must be smaller than second split layer")
    return first, second


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Simulate 3-stage split inference latency from benchmark JSON.")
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
    parser.add_argument("--request-rate", type=float, default=None, help="Open-loop arrival rate in requests per second.")
    parser.add_argument("--prefill-sp1-transfer-dtype", default=DEFAULT_PREFILL_SP1_TRANSFER_DTYPE)
    parser.add_argument("--prefill-sp1-group-size", type=int, default=DEFAULT_PREFILL_SP1_GROUP_SIZE)
    parser.add_argument("--prefill-sp1-mixed-keep-percent", type=float, default=DEFAULT_PREFILL_SP1_MIXED_KEEP_PERCENT)
    parser.add_argument(
        "--prefill-sp2-transfer-dtype",
        "--prefill-transfer-dtype",
        dest="prefill_sp2_transfer_dtype",
        default=DEFAULT_PREFILL_SP2_TRANSFER_DTYPE,
    )
    parser.add_argument(
        "--prefill-sp2-group-size",
        "--prefill-group-size",
        dest="prefill_sp2_group_size",
        type=int,
        default=DEFAULT_PREFILL_SP2_GROUP_SIZE,
    )
    parser.add_argument(
        "--prefill-sp2-mixed-keep-percent",
        "--prefill-mixed-keep-percent",
        dest="prefill_sp2_mixed_keep_percent",
        type=float,
        default=DEFAULT_PREFILL_SP2_MIXED_KEEP_PERCENT,
    )
    parser.add_argument("--decode-transfer-dtype", "--transfer-dtype", dest="decode_transfer_dtype", default=DEFAULT_DECODE_TRANSFER_DTYPE)
    parser.add_argument("--decode-group-size", "--group-size", dest="decode_group_size", type=int, default=DEFAULT_DECODE_GROUP_SIZE)
    parser.add_argument(
        "--decode-mixed-keep-percent",
        "--mixed-keep-percent",
        dest="decode_mixed_keep_percent",
        type=float,
        default=DEFAULT_DECODE_MIXED_KEEP_PERCENT,
    )
    parser.add_argument("--index-bytes", type=int, default=DEFAULT_INDEX_BYTES)
    parser.add_argument("--ignore-qdq-time", action="store_true")
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--output-csv", default=None)
    return parser


def result_to_dict(result: SimulationResult) -> dict[str, Any]:
    return {
        "concurrency": result.concurrency,
        "num_requests": result.num_requests,
        "request_rate": result.request_rate,
        "config": result.config,
        "metrics": result.metrics,
        "resources": result.resources,
    }


def write_csv(path: str | Path, results: list[SimulationResult]) -> None:
    rows = []
    for result in results:
        row = {"concurrency": result.concurrency}
        row.update(result.metrics)
        for name, data in result.resources.items():
            row[f"{name}_utilization"] = data["utilization"]
        rows.append(row)
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = build_parser().parse_args()
    with Path(args.perf_json).open("r", encoding="utf-8") as handle:
        perf = json.load(handle)

    if args.split_layers is not None:
        perf_layers = tuple(perf.get("model_info", {}).get("split_layers", ()))
        if perf_layers and perf_layers != args.split_layers:
            raise ValueError(f"perf json split layers {perf_layers} do not match --split-layers {args.split_layers}")

    simulator = PipelineSimulator(
        perf=perf,
        prompt_len=args.prompt_len,
        output_len=args.output_len,
        sp1_bandwidth_gbps=args.sp1_bandwidth_gbps,
        sp2_bandwidth_gbps=args.sp2_bandwidth_gbps,
        max_decode_batch_size=args.max_decode_batch_size,
        prefill_sp1_transfer_dtype=args.prefill_sp1_transfer_dtype,
        prefill_sp1_group_size=args.prefill_sp1_group_size,
        prefill_sp1_mixed_keep_percent=args.prefill_sp1_mixed_keep_percent,
        prefill_sp2_transfer_dtype=args.prefill_sp2_transfer_dtype,
        prefill_sp2_group_size=args.prefill_sp2_group_size,
        prefill_sp2_mixed_keep_percent=args.prefill_sp2_mixed_keep_percent,
        decode_transfer_dtype=args.decode_transfer_dtype,
        decode_group_size=args.decode_group_size,
        decode_mixed_keep_percent=args.decode_mixed_keep_percent,
        index_bytes=args.index_bytes,
        ignore_qdq_time=args.ignore_qdq_time,
    )
    if (args.num_requests is None) != (args.request_rate is None):
        raise ValueError("--num-requests and --request-rate must be provided together")
    if args.num_requests is not None:
        if args.concurrency is not None:
            raise ValueError("--concurrency cannot be used with --num-requests/--request-rate")
        results = [simulator.run_open_loop(num_requests=args.num_requests, request_rate=args.request_rate)]
    else:
        concurrencies = [args.concurrency] if args.concurrency is not None else args.concurrency_sweep
        results = [simulator.run(concurrency) for concurrency in concurrencies]
    output = {"results": [result_to_dict(result) for result in results]}
    text = json.dumps(output, indent=2)
    print(text)

    if args.output_json is not None:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text + "\n", encoding="utf-8")
    if args.output_csv is not None:
        write_csv(args.output_csv, results)


if __name__ == "__main__":
    main()
