import logging
from app.utils.logger import BoundLogger


def test_structured_logging(caplog):
    logger = BoundLogger(logging.getLogger("test.structured"), session_id="s1")
    with caplog.at_level(logging.INFO):
        logger.bind(task_id="t1").info("Processed %s", "document", source_url="dummy", name="custom")
    record = caplog.records[-1]
    assert record.getMessage() == "Processed document"
    assert record.session_id == "s1"
    assert record.task_id == "t1"
    assert record.source_url == "dummy"
    assert record.context_name == "custom"
