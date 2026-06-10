import logging

from split_infer import configure_logging, get_logger


def test_get_logger_configures_split_infer_logger():
    configure_logging(logging.DEBUG)
    logger = get_logger("test")

    assert logger.name == "split_infer.test"
    assert logging.getLogger("split_infer").handlers
    assert logging.getLogger("split_infer").level == logging.DEBUG

