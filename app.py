import json
import streamlit as st
from cv_parser import load_model_and_tokenizer, parse_cv_from_upload

st.set_page_config(page_title="CV Extractor", layout="wide")
st.title("CV Parser (Mistral-Nemo)")


@st.cache_resource
def get_model():
    return load_model_and_tokenizer()


uploaded_file = st.file_uploader("ارفع ملف CV بصيغة PDF", type=["pdf"])
max_new_tokens = st.slider("max_new_tokens", 200, 2000, 1000, 100)

if uploaded_file and st.button("استخراج البيانات"):
    with st.spinner("جاري تحميل الموديل/تحليل الملف..."):
        tokenizer, model = get_model()
        result = parse_cv_from_upload(uploaded_file, tokenizer, model, max_new_tokens)

    if result["parsed_data"] is not None:
        st.success("تم الاستخراج بنجاح")
        st.json(result["parsed_data"])
        st.download_button(
            "تحميل JSON",
            data=json.dumps(result["parsed_data"], ensure_ascii=False, indent=2),
            file_name="cv_parsed.json",
            mime="application/json",
        )
    else:
        st.warning(f"تعذر تحويل المخرج لـ JSON: {result['parse_error']}")

    with st.expander("الرد الخام من الموديل"):
        st.code(result["raw_response"], language="text")