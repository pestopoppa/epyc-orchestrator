import pytest

from src.graph.resolved_snapshot import (
    SNAPSHOT_HEADER, RII_DECLINED, ResolvedState, assert_no_attention_suppression,
    build_cicm_fixtures, build_interax_detached_snapshot, score_cicm,
)
from src.graph.session_log import ConsolidatedSegment, check_supersession_with_state


def _seg():
    return ConsolidatedSegment(
        turn_range=(1, 2), granular_blocks=[], consolidated="the model size gpu memory budget model", trigger="t",
    )


def test_supersession_integration():
    st = ResolvedState()
    st.ingest("size = 30B", 1)
    seg = _seg()
    flagged, block = check_supersession_with_state(
        "correction: the model size gpu memory budget model, size is now 35B", [seg], 2, st)
    assert flagged == [seg] and seg.superseded
    assert "size = 35B (turn 2)" in block and "[superseded: 30B]" in block


def test_snapshot_format_deterministic():
    st = ResolvedState()
    st.update("b", "2", 1)
    st.update("a", "1", 1)
    out = st.render()
    assert out.splitlines()[0] == SNAPSHOT_HEADER
    assert out.splitlines()[1].startswith("- a") and out == st.render()
    assert ResolvedState().render() == ""


def test_stale_update_ignored_and_deferred_merge():
    st = ResolvedState()
    st.merge_deferred([("k", "new", 5), ("k", "old", 1), ("k", "mid", 3)])
    assert st.current("k") == "new" and st.superseded("k") == ["old", "mid"]
    assert st.update("k", "ancient", 0) is False


def test_interax_detached_snapshot():
    st = ResolvedState()
    st.ingest("port = 80", 1)
    st.ingest("port is now 8080", 2)
    out = build_interax_detached_snapshot("deploy", st, "use new port")
    assert "Redirect: use new port" in out and "port = 8080 (turn 2)" in out


def test_cicm_40_of_40():
    fx = build_cicm_fixtures()
    assert len(fx) == 40
    res = score_cicm(fx)
    assert res == {"passed": 40, "total": 40, "adherence": 1.0}
    assert score_cicm(fx) == res


def test_rii_decline_contract():
    assert RII_DECLINED is True
    assert_no_attention_suppression(rii=False, other=True)
    with pytest.raises(ValueError, match="declined"):
        assert_no_attention_suppression(attention_suppression=True)
