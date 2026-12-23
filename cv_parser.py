import os
import re
import tempfile
import torch
from langchain_classic.output_parsers import ResponseSchema, StructuredOutputParser
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import PromptTemplate
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "mistralai/Mistral-Nemo-Instruct-2407"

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


def load_model_and_tokenizer(model_name: str = MODEL_NAME):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    return tokenizer, model


def extract_text_from_path(pdf_path: str) -> str:
    pages = PyPDFLoader(pdf_path).load()
    return "\n".join(p.page_content for p in pages)


def extract_text_from_upload(uploaded_file) -> str:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name
    try:
        return extract_text_from_path(tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def generate_text(prompt: str, tokenizer, model, max_new_tokens: int = 1000) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]

    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        top_k=50,
        top_p=0.95,
        temperature=0.7,
    )
    gen_tokens = outputs[0][input_len:]
    return tokenizer.decode(gen_tokens, skip_special_tokens=True)


def extract_json_block(text: str):
    matches = re.findall(r"```json\s*(.*?)\s*```", text, re.DOTALL)
    if matches:
        return f"```json\n{matches[-1]}\n```"
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        return f"```json\n{stripped}\n```"
    return None


def parse_cv_from_upload(uploaded_file, tokenizer, model, max_new_tokens: int = 1000):
    user_input = extract_text_from_upload(uploaded_file)
    prompt = PromptTemplate(
        template=CV_EXTRACTION_TEMPLATE,
        input_variables=["user_input", "format_instructions"],
    ).format(
        user_input=user_input,
        format_instructions=FORMAT_INSTRUCTIONS,
    )

    raw_response = generate_text(prompt, tokenizer, model, max_new_tokens=max_new_tokens)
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