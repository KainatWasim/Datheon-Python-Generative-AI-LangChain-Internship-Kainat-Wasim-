# AI Invoice Analyzer

An AI-powered invoice analysis tool built using Python, Google Gemini API, and Pydantic.

## Project Overview

AI Invoice Analyzer extracts important information from invoice documents and converts unstructured invoice data into structured, validated JSON.

## Features

- Google Gemini API integration
- Parameterized prompt templates
- Few-shot prompting examples
- Pydantic data validation
- Invoice text analysis
- PDF text extraction
- Multiple PDF processing
- JSON file generation
- Error handling and retry mechanism

## Technologies Used

- Python
- Google Gemini API
- Pydantic
- Google GenAI SDK
- PyPDF
- Python Dotenv

## Project Structure

```text
AI-Invoice-Analyzer/
│
├── main.py
├── requirements.txt
├── README.md
├── .env
├── .gitignore
├── invoices/
└── invoice_results/