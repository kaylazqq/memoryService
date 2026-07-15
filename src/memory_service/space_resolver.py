from __future__ import annotations

from typing import Any

from .call_logger import CallLogger


class SpaceResolver:
    def __init__(
        self,
        *,
        logger: CallLogger | None = None,
        mock_space_management: bool = True,
        mock_space_prefix: str = "local-space",
    ) -> None:
        self._logger = logger
        self._mock_space_management = mock_space_management
        self._mock_space_prefix = mock_space_prefix

    def create_space(self, *, team_id: str) -> dict[str, Any]:
        if not self._mock_space_management:
            raise RuntimeError(
                "AgentArts space creation is not wired yet. Preload team_id -> space_id "
                "or enable MEMORY_SERVICE_MOCK_SPACE_MANAGEMENT."
            )
        if "{team_id}" in self._mock_space_prefix:
            space_id = self._mock_space_prefix.format(team_id=_safe_id(team_id))
        else:
            space_id = self._mock_space_prefix
        response = {
            "id": space_id,
            "team_id": team_id,
            "mode": "local-space-management",
        }
        if self._logger:
            self._logger.record(
                category="space",
                operation="create_space.local",
                request={"team_id": team_id},
                response=response,
            )
        return response


def _safe_id(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in value).strip("-") or "default"
