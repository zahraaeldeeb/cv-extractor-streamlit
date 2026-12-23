import os
import re
import tempfile
from huggingface_hub import InferenceClient
from langchain_classic.output_parsers import ResponseSchema, StructuredOutputParser
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import PromptTemplate

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
SCHEMAS = [
    ResponseSchema(name="full name", description="full name (string)"),
    ResponseSchema(name="email", description="email (string)"),
    ResponseSchema(
        name="education",
        description='list of objects: [{"degree" : str , "institution" : str ,"year" : str}]',
    ),
    ResponseSchema(name="skills", description="list of strings"),
    ResponseSchema(
        name="experience",
        description='list of objects: [{"role" : str , "company" : str ,"years" : str}]',
    ),
]

OUTPUT_PARSER = StructuredOutputParser.from_response_schemas(SCHEMAS)
FORMAT_INSTRUCTIONS = OUTPUT_PARSER.get_format_instructions()

CV_EXTRACTION_TEMPLATE = """
Extract the candidate information from the resume below.
Return only a valid JSON object. No explanation, no markdown, no extra text.

The JSON must follow exactly this structure:
Respond ONLY in JSON format as follows:
{format_instructions}

Example Input:
"
John Smith – john.smith@email.com
Education: B.Sc. Computer Science, MIT, 2020
Skills: Python, Machine Learning, Data Analysis
Experience:
- Software Engineer at Google (2020–2023)
- Data Scientist at OpenAI (2023–Present)
"

Resume:
{user_input}
"""


def extract_text_from_upload(uploaded_file) -> str:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name
    try:
        pages = PyPDFLoader(tmp_path).load()
        return "\n".join(p.page_content for p in pages)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

from google import genai

def generate_text_api(prompt: str, api_key: str, max_new_tokens: int = 1000) -> str:
    client = genai.Client(api_key=api_key.strip())
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt[:12000],
        config={
            "max_output_tokens": min(int(max_new_tokens), 1024),
            "temperature": 0.2,
        },
    )
    return response.text or ""


def extract_json_block(text: str):
    matches = re.findall(r"```json\s*(.*?)\s*```", text, re.DOTALL)
    if matches:
        return f"```json\n{matches[-1]}\n```"
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        return f"```json\n{stripped}\n```"
    return None


def parse_cv_from_upload(uploaded_file, hf_token: str, max_new_tokens: int = 1000):
    user_input = extract_text_from_upload(uploaded_file)
    prompt = PromptTemplate(
        template=CV_EXTRACTION_TEMPLATE,
        input_variables=["user_input", "format_instructions"],
    ).format(
        user_input=user_input,
        format_instructions=FORMAT_INSTRUCTIONS,
    )

    raw_response = generate_text_api(prompt, hf_token=hf_token, max_new_tokens=max_new_tokens)
    json_block = extract_json_block(raw_response)

    parsed_data = None
    parse_error = None
    if json_block:
        try:
            parsed_data = OUTPUT_PARSER.parse(json_block)
        except Exception as exc:
            parse_error = str(exc)
    else:
        parse_error = "لم يتم العثور على JSON واضح في رد الموديل."

    return {
        "parsed_data": parsed_data,
        "parse_error": parse_error,
        "raw_response": raw_response,
        "raw_text": user_input,
    }
