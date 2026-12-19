"""Streamlit entry point for Outreach."""

from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components


STATIC = Path(__file__).resolve().parent / "studio"


@st.cache_resource(show_spinner="Preparing the models and holdout data…")
def load_studio():
    from src.prediction import Predictor

    return Predictor()


def main():
    st.set_page_config(
        page_title="Outreach · Bank marketing", layout="wide", initial_sidebar_state="collapsed"
    )
    st.markdown(
        """<style>
    [data-testid="stHeader"],.main > footer,[data-testid="stToolbar"],.stAppDeployButton {display:none!important}
    .main .block-container {max-width:none;padding:0;margin:0}
    .main [data-testid="element-container"]:has(iframe) {position:fixed;inset:0;z-index:5;background:#FAF9F5}
    .main iframe {display:block;width:100%!important;height:100dvh!important;border:0}
    .main [data-stale="true"] {opacity:1!important;transition:none!important}
    </style>""",
        unsafe_allow_html=True,
    )
    studio = load_studio()
    view = components.declare_component("outreach", path=str(STATIC))
    previous = st.session_state.get("reply", {})
    # Reply on this rerun so the input keeps focus.
    request = st.session_state.get("outreach")
    response = previous
    if request and request["id"] != previous.get("id"):
        response = {"id": request["id"]}
        try:
            if request["route"] not in ("records", "score", "global"):
                raise ValueError("Unknown request")
            response["data"] = studio.query(request["route"], request["body"])
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            response["error"] = str(exc)
        except Exception:
            import traceback

            traceback.print_exc()
            response["error"] = "Analysis unavailable. Check the server log."
        st.session_state["reply"] = response
    view(config=studio.config, reply=response, key="outreach")


if __name__ == "__main__":
    main()
