"""The helper that puts loguru's process-wide configuration back for other tests."""

from loguru import logger

from api.tests.support.loguru_state import loguru_configuration_restored


def _extra_of_one_record():
    extras = []
    sink = logger.add(lambda message: extras.append(dict(message.record["extra"])))
    try:
        logger.warning("probe")
    finally:
        logger.remove(sink)
    return extras[0]


def test_a_configuration_made_inside_the_block_does_not_outlive_it():
    before = _extra_of_one_record()

    with loguru_configuration_restored():
        logger.configure(
            extra={"set_inside": True},
            patcher=lambda record: record["extra"].update(patched_inside=True),
        )

    assert _extra_of_one_record() == before
