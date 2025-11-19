import json, pathlib, streamlit as st
st.set_page_config(page_title="HIL Approval", page_icon="✅", layout="centered")
st.title("Optimizer Approval")
info_path = pathlib.Path("data/hil_info.json")
approval_path = pathlib.Path("data/hil_approval.json")
st.write("If the pipeline paused for review, click **Approve** to continue.")
if info_path.exists():
    st.subheader("Context")
    st.json(json.loads(info_path.read_text()))
if st.button("Approve and Resume"):
    approval_path.write_text(json.dumps({"approve": True}))
    st.success("Approved. The pipeline will resume.")
