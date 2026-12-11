from unittest.mock import MagicMock, patch

import pytest
from ragaai_catalyst.prompt_manager import PromptManager
from ragaai_catalyst.ragaai_catalyst import RagaAICatalyst


def _mock_projects_response(projects):
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = {"data": {"content": projects}}
    return resp


def test_prompt_manager_raises_value_error_for_unknown_project(monkeypatch):
    monkeypatch.setattr(RagaAICatalyst, "BASE_URL", "https://catalyst.example.com/api")
    monkeypatch.setenv("RAGAAI_CATALYST_TOKEN", "test-token")

    mock_resp = _mock_projects_response([{"id": 101, "name": "existing-project"}])
    with (
        patch("ragaai_catalyst.prompt_manager.requests.get", return_value=mock_resp),
        pytest.raises(
            ValueError, match="Project not found. Please enter a valid project name"
        ),
    ):
        PromptManager(project_name="nonexistent-project")


def test_prompt_manager_raises_value_error_for_empty_project_list(monkeypatch):
    monkeypatch.setattr(RagaAICatalyst, "BASE_URL", "https://catalyst.example.com/api")
    monkeypatch.setenv("RAGAAI_CATALYST_TOKEN", "test-token")

    mock_resp = _mock_projects_response([])
    with (
        patch("ragaai_catalyst.prompt_manager.requests.get", return_value=mock_resp),
        pytest.raises(
            ValueError, match="Project not found. Please enter a valid project name"
        ),
    ):
        PromptManager(project_name="any-project")


def test_prompt_manager_sets_project_id_for_valid_project(monkeypatch):
    monkeypatch.setattr(RagaAICatalyst, "BASE_URL", "https://catalyst.example.com/api")
    monkeypatch.setenv("RAGAAI_CATALYST_TOKEN", "test-token")

    mock_resp = _mock_projects_response(
        [
            {"id": 101, "name": "other-project"},
            {"id": 202, "name": "target-project"},
        ]
    )
    with patch("ragaai_catalyst.prompt_manager.requests.get", return_value=mock_resp):
        pm = PromptManager(project_name="target-project")

    assert pm.project_id == 202
    assert pm.headers["X-Project-Id"] == "202"
