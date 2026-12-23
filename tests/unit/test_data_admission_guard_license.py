import pytest

from src.autopilot_core import data_admission_guard as g

EV = {"evidenceScope": "exact-release", "release": "1.2.3", "artifact_digest": "sha256:abc"}


def chk(lic, **kw):
    return g.check_training_row_admission({"id": "r", "source_license_spdx": lic}, **kw)


@pytest.mark.parametrize("lic", [
    "NOASSERTION", "NONE", "", "   ", None, "LicenseRef-MITNC-1.0", "LicenseRef-Custom",
    "MIT AND LicenseRef-MITNC-1.0", "MIT OR NOASSERTION", "Apache-2.0 WITH LLVM-exception",
    "MIT WITH Commons-Clause", "(MIT AND", "MIT AND", "unknown", "GPL-3.0-only",
])
def test_rejected(lic):
    v = chk(lic)
    assert not v.admitted and "missing_source_license_spdx" in v.reasons


@pytest.mark.parametrize("lic", ["MIT", "apache-2.0", "(MIT OR Apache-2.0) AND BSD-3-Clause"])
def test_allowlisted(lic):
    assert chk(lic).admitted


def test_mixed_scopes_fail_closed():
    row = {"source_license_spdx": "MIT", "metadata": {"source_license_spdx": "LicenseRef-MITNC-1.0"}}
    v = g.check_training_row_admission(row)
    assert not v.admitted and "license_not_allowlisted" in v.reasons


def test_evidence_scope():
    def r(ev):
        return g.check_training_row_admission(
            {"source_license_spdx": "MIT", "license_evidence": ev}, require_release_evidence=True)
    assert r(EV).admitted
    assert "license_evidence_upstream_head_review_required" in r({**EV, "evidenceScope": "upstream-head"}).reasons
    assert "license_evidence_scope_invalid" in r({"release": "1"}).reasons
    assert "license_evidence_not_artifact_bound" in r({"evidenceScope": "exact-release"}).reasons
    assert "license_evidence_not_allowlisted" in r({**EV, "license_spdx": "LicenseRef-MITNC-1.0"}).reasons
    assert "license_evidence_missing" in g.check_training_row_admission(
        {"source_license_spdx": "MIT"}, require_release_evidence=True).reasons
    # head evidence rejected even when not strictly required
    assert not g.check_training_row_admission(
        {"source_license_spdx": "MIT", "license_evidence": {**EV, "evidenceScope": "head"}}).admitted


def test_quarantine_still_enforced_with_valid_license():
    row = {"pool": "coding_baseline", "source_license_spdx": "MIT", "license_evidence": EV}
    v = g.check_training_row_admission(row, require_release_evidence=True)
    assert not v.admitted and "blocked_pool:coding_baseline" in v.reasons
    assert not g.check_training_row_admission({"usage": "quarantine_only", "source_license_spdx": "MIT"}).admitted
    assert not g.check_training_row_admission({"training_admissible": "no", "source_license_spdx": "MIT"}).admitted


def test_require_helper_raises():
    with pytest.raises(g.DataAdmissionError):
        g.require_admissible_training_rows([{"source_license_spdx": "NOASSERTION"}], require_spdx_always=True)


# --- MITNC-1.0 relicense regression: first-party rows stay green, external LicenseRef-* stays closed ---

def test_first_party_rows_without_external_provenance_admitted():
    rows = [{"id": "fp1", "prompt": "p", "completion": "c"}, {"id": "fp2", "messages": []}]
    assert not any(g.has_external_dataset_provenance(r) for r in rows)
    assert g.require_admissible_training_rows(rows) == rows


def test_external_licenseref_rows_fail_closed_via_require_helper():
    row = {"id": "ext", "pool": "external", "source_license_spdx": "LicenseRef-MITNC-1.0"}
    assert g.has_external_dataset_provenance(row)
    with pytest.raises(g.DataAdmissionError):
        g.require_admissible_training_rows([row])
    admitted, rejected = g.filter_admissible_training_rows([row])
    assert not admitted and "license_not_allowlisted" in rejected[0].reasons


def test_first_party_row_with_licenseref_stamp_still_rejected_when_spdx_required():
    v = g.check_training_row_admission({"id": "fp", "source_license_spdx": "LicenseRef-MITNC-1.0"})
    assert not v.admitted and "license_not_allowlisted" in v.reasons
