# CV Extractor (Streamlit)

https://cv-extractor-app-zahraa.streamlit.app/

A Streamlit app that extracts structured candidate information from PDF resumes using LangChain output schemas and `mistralai/Mistral-Nemo-Instruct-2407`.

## Project Structure

```text
cv_app/
├── app.py              # Streamlit UI
├── cv_parser.py        # PDF loading, prompt formatting, model inference & JSON parsing
├── requirements.txt    # Python dependencies
├── .gitignore
└── README.md
