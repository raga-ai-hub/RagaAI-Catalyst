import json

import pytest
from ragaai_catalyst.guardrails_manager import GuardrailsManager


@pytest.mark.parametrize(
    "alternate_response",
    [
        'Cannot answer: "restricted" content',
        "Line 1\nLine 2",
        r"Path C:\temp\file",
        'Injected", "extra": "value',
    ],
)
def test_guardrail_config_payload_serializes_alternate_response_as_valid_json(
    alternate_response,
):
    manager = GuardrailsManager.__new__(GuardrailsManager)
    payload = manager._get_guardrail_config_payload(
        {"alternateResponse": alternate_response}
    )

    parsed_args = json.loads(payload["failAction"]["args"])
    assert parsed_args == {"alternateResponse": alternate_response}


def test_guardrail_config_payload_uses_default_alternate_response():
    manager = GuardrailsManager.__new__(GuardrailsManager)
    payload = manager._get_guardrail_config_payload({})

    parsed_args = json.loads(payload["failAction"]["args"])
    assert parsed_args == {"alternateResponse": "This is the Alternate Response"}
