import logging

from split_infer import InferenceEngine, SplitPoint, configure_logging, get_logger


logger = get_logger(__name__)

def send_fn1(hidden_states, **kwargs):
    kwargs["iter_cnt"] = kwargs.get("iter_cnt", -1) + 1
    if kwargs["iter_cnt"] == 0:
        logger.debug("Stage Prefill >>>")
    else:
        logger.debug(f"Stage Decode{kwargs['iter_cnt']-1} >>>")
    return hidden_states, kwargs

def send_fn2(hidden_states, **kwargs):
    return hidden_states, kwargs

def recv_fn(hidden_states, **kwargs):
    return hidden_states, kwargs


def main() -> None:
    configure_logging(logging.INFO)
    
    engine = InferenceEngine(
        model_name_or_path="/home/share/models/GLM-4-9B-0414/",
        device="cuda",
        dtype="float16",
        use_cache=True,
        max_input_tokens=128,
        split_points=[SplitPoint(layer_idx=1, send_fn=send_fn1, recv_fn=recv_fn), SplitPoint(layer_idx=37, send_fn=send_fn2, recv_fn=recv_fn)],
    )
    print(engine.generate("你是谁", max_output_tokens=32,apply_chat_template=True))


if __name__ == "__main__":
    main()
