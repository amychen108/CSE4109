import streamlit as st


def render_layout():
    """Render the Symphony DX page header and sidebar."""

    st.markdown(
        """
        <div style="display:flex; align-items:center; justify-content:space-between;
                    padding:0.55rem 0 0.85rem 0;">
            <div style="display:flex; align-items:center; gap:0.7rem;">
                <div style="width:44px; height:44px; border-radius:12px;
                            background:linear-gradient(135deg,#183b56,#1aa6a6);
                            display:flex; align-items:center; justify-content:center;
                            color:white; font-size:1.45rem; box-shadow:0 8px 20px rgba(24,59,86,.16);">✚</div>
                <div>
                    <div style="font-size:1.55rem; line-height:1.1; font-weight:800; color:#17243a;">Symphony DX</div>
                    <div style="font-size:.83rem; color:#718096; margin-top:.22rem; letter-spacing:.08em;
                                text-transform:uppercase;">AI triage research</div>
                </div>
            </div>
            <div style="border:1px solid #dbe5ee; background:#ffffff; border-radius:999px;
                        padding:.45rem .75rem; color:#526579; font-size:.78rem; font-weight:700;
                        box-shadow:0 5px 14px rgba(31,54,78,.05);">● &nbsp; Research demo</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown(
            """
            <div style="padding:.35rem 0 .65rem 0;">
                <div style="font-size:.72rem; text-transform:uppercase; letter-spacing:.12em;
                            color:#8492a6; font-weight:800;">Symphony DX</div>
                <div style="font-size:1.18rem; font-weight:800; color:#17243a; margin-top:.25rem;
                            line-height:1.25;">A smarter view of<br>triage urgency</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.caption("Explore how symptoms, history, and vital signs affect the model’s recommendation.")
        st.markdown("---")
        st.markdown("#### Demo flow")
        st.markdown(
            """
            <div style="display:grid; gap:.6rem;">
              <div style="padding:.65rem .75rem; border:1px solid #e1e7ef; border-radius:9px; background:#fafcff;"><b>1</b>&nbsp;&nbsp; Describe symptoms</div>
              <div style="padding:.65rem .75rem; border:1px solid #e1e7ef; border-radius:9px; background:#fafcff;"><b>2</b>&nbsp;&nbsp; Add optional context</div>
              <div style="padding:.65rem .75rem; border:1px solid #e1e7ef; border-radius:9px; background:#fafcff;"><b>3</b>&nbsp;&nbsp; Review the result</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("---")
        st.info("**Research use only**\n\nThis project is not a medical device and does not replace a clinician.")