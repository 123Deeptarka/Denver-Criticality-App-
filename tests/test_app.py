"""Smoke test for the Streamlit criticality app: every road status renders in both map views without errors."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "streamlit_app.py"
pytestmark = pytest.mark.skipif(not (ROOT / "data/detours.npz").exists(),
                                reason="run scripts/build_app_data.py first")

# one road per status: bridge, no_flow, disconnects, top-ranked solved, solved within noise
CASES = [(396, "Strands 345 trips"), (396, "Study-area edge"), (599, "No traffic in the model"), (2355, "Strands 417 trips"),
         (7587, "Detours reach"), (4407, "within solver noise")]


@pytest.mark.parametrize("road,text", CASES)
@pytest.mark.parametrize("view", [0, 1])
def test_app_renders(road, text, view):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    label = next(o for o in at.selectbox[0].options if o.endswith(f"road {road}"))
    at.selectbox[0].set_value(label)
    at.radio[0].set_value(at.radio[0].options[view])
    at.run()
    assert not at.exception
    msgs = " ".join(m.value for m in [*at.info, *at.error, *at.warning])
    assert text in msgs
