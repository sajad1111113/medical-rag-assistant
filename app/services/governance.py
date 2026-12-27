"""Source governance registry and lifecycle management."""

from datetime import datetime, timezone
from typing import Optional

from app.models.source import (
    LicenseStatus,
    MedicalSource,
    MedicalSourceCreate,
    MedicalSourceUpdate,
    ReviewStatus,
)


class SourceGovernanceError(ValueError):
    """Raised when source governance rules are violated."""


class SourceGovernanceService:
    """Manages medical source registration, approval, deactivation, and replacement."""

    def __init__(self) -> None:
        self._sources: dict[str, MedicalSource] = {}

    def register_source(self, payload: MedicalSourceCreate) -> MedicalSource:
        """Register a new medical source with mandatory metadata."""
        if payload.source_id in self._sources:
            raise SourceGovernanceError(f"Source '{payload.source_id}' is already registered.")
        source = MedicalSource(**payload.model_dump())
        self._sources[source.source_id] = source
        return source

    def get_source(self, source_id: str) -> MedicalSource:
        """Fetch a registered source or raise if not found."""
        source = self._sources.get(source_id)
        if not source:
            raise SourceGovernanceError(f"Source '{source_id}' is not registered.")
        return source

    def list_sources(self, operational_only: bool = False) -> list[MedicalSource]:
        """List all registered sources, optionally filtered to operational ones."""
        sources = list(self._sources.values())
        if operational_only:
            return [s for s in sources if s.is_operational()]
        return sources

    def update_source(self, source_id: str, patch: MedicalSourceUpdate) -> MedicalSource:
        """Update metadata or governance status of an existing source."""
        source = self.get_source(source_id)
        updates = patch.model_dump(exclude_unset=True)
        updated = source.model_copy(
            update={**updates, "updated_at": datetime.now(timezone.utc)}
        )
        self._sources[source_id] = updated
        return updated

    def approve_for_operation(
        self,
        source_id: str,
        license_status: LicenseStatus = LicenseStatus.LICENSED,
    ) -> MedicalSource:
        """Approve a source and verify its license status for operational RAG use."""
        if license_status not in {LicenseStatus.LICENSED, LicenseStatus.OPEN_ACCESS}:
            raise SourceGovernanceError(
                "Only 'licensed' or 'open_access' sources can be approved for operational use."
            )
        return self.update_source(
            source_id,
            MedicalSourceUpdate(
                license_status=license_status,
                review_status=ReviewStatus.APPROVED,
                is_active=True,
            ),
        )

    def deactivate_source(self, source_id: str) -> MedicalSource:
        """Disable a source from operational retrieval without deleting audit history."""
        return self.update_source(source_id, MedicalSourceUpdate(is_active=False))

    def supersede_source(
        self,
        old_source_id: str,
        new_source_payload: MedicalSourceCreate,
    ) -> tuple[MedicalSource, MedicalSource]:
        """Replace an older edition with a newer one and link replacement metadata."""
        old_source = self.get_source(old_source_id)
        new_source = self.register_source(new_source_payload)
        deactivated_old = old_source.model_copy(
            update={
                "is_active": False,
                "replaced_by_source_id": new_source.source_id,
                "updated_at": datetime.now(timezone.utc),
            }
        )
        self._sources[old_source_id] = deactivated_old
        return deactivated_old, new_source

    def assert_ingestable(self, source_id: str) -> MedicalSource:
        """Verify that a source is registered and has a valid license before ingestion."""
        source = self.get_source(source_id)
        if source.license_status not in {LicenseStatus.LICENSED, LicenseStatus.OPEN_ACCESS}:
            raise SourceGovernanceError(
                f"Source '{source_id}' cannot be ingested: license_status is '{source.license_status.value}'."
            )
        return source
