"""Source component boxes must not silently replace whole-cabinet instance boxes."""
from scripts.data.audit_cabinet_scope import component_conflict


def test_component_overlap_is_flagged_but_matching_full_furniture_is_not() -> None:
    drawer = (9,.5,.5,.05,.05)
    cabinet = (9,.5,.5,.5,.7)
    assert component_conflict(drawer,[drawer],[drawer],[cabinet])
    assert not component_conflict(cabinet,[cabinet],[drawer],[cabinet])
    assert not component_conflict(drawer,[],[drawer],[])
