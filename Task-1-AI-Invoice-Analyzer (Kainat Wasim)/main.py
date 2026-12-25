import os
import json
import time

from pathlib import Path
from pypdf import PdfReader
from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel, Field, ValidationError


# 1. Load Environment Variables
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY .env file mein nahi mili.")

client = genai.Client(api_key=API_KEY)


# 2. Invoice Item Schema
class InvoiceItem(BaseModel):
    description: str
    quantity: float | None = None
    unit_price: float | None = Field(default=None, ge=0)
    amount: float | None = Field(default=None, ge=0)


# 3. Invoice Data Schema
class InvoiceData(BaseModel):
    invoice_number: str | None = None
    invoice_date: str | None = None
    vendor_name: str | None = None
    customer_name: str | None = None
    currency: str | None = None

    items: list[InvoiceItem] = Field(default_factory=list)

    subtotal: float | None = Field(default=None, ge=0)
    tax: float | None = Field(default=None, ge=0)
    total_amount: float | None = Field(default=None, ge=0)


# 4. Parameterized Prompt Template
# Few-Shot Prompt Template

PROMPT_TEMPLATE = """
You are an expert AI Invoice Analyzer.

Your task is to extract structured information from invoice text.

Follow these rules:
1. Extract only information available in the invoice.
2. Never invent missing information.
3. Use null for missing fields.
4. Extract every product separately.
5. Calculate nothing yourself.
6. Follow the provided JSON schema.

EXAMPLE 1:

Invoice Text:
ABC Store
Invoice Number: INV-101
Customer: Ali Ahmed
Laptop: Quantity 1, Price 50000 PKR
Tax: 2500 PKR
Total: 52500 PKR

Expected Output:
{{
    "invoice_number": "INV-101",
    "vendor_name": "ABC Store",
    "customer_name": "Ali Ahmed",
    "currency": "PKR",
    "total_amount": 52500
}}

EXAMPLE 2:

Invoice Text:
Tech World
Invoice Number: TW-202
Customer: Sara
Keyboard: Quantity 2, Price 2500 PKR
Total: 5000 PKR

Expected Output:
{{
    "invoice_number": "TW-202",
    "vendor_name": "Tech World",
    "customer_name": "Sara",
    "currency": "PKR",
    "total_amount": 5000
}}

NOW ANALYZE THIS INVOICE:

{invoice_text}

Extract all available information according to the JSON schema.
"""
# PDF Text Extraction Function
def extract_text_from_pdf(pdf_path):

    if not os.path.exists(pdf_path):
        raise FileNotFoundError("PDF file nahi mili!")

    if not pdf_path.lower().endswith(".pdf"):
        raise ValueError("Please PDF file select karein.")

    reader = PdfReader(pdf_path)

    extracted_text = []

    for page in reader.pages:
        page_text = page.extract_text()

        if page_text:
            extracted_text.append(page_text)

    invoice_text = "\n".join(extracted_text).strip()

    if not invoice_text:
        raise ValueError(
            "PDF se text extract nahi hua. "
            "Mumkin hai PDF scanned image ho."
        )

    return invoice_text

# 5. Invoice Analysis Function
def analyze_invoice(invoice_text):

    prompt = PROMPT_TEMPLATE.format(
        invoice_text=invoice_text
    )

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config={
            "temperature": 0.1,
            "response_mime_type": "application/json",
            "response_schema": InvoiceData
        }
    )

    if not response.text:
        raise ValueError("Gemini returned an empty response.")

    # Validate AI-generated JSON
    validated_data = InvoiceData.model_validate_json(
        response.text
    )

    return validated_data

# Multiple PDF Invoice Processing
def process_multiple_pdfs(folder_path):

    folder = Path(folder_path)

    if not folder.exists() or not folder.is_dir():
        raise ValueError("Invalid folder path!")

    pdf_files = list(folder.glob("*.pdf"))

    if not pdf_files:
        print("No PDF files found!")
        return

    output_folder = Path("invoice_results")
    output_folder.mkdir(exist_ok=True)

    for pdf_file in pdf_files:

        print(f"\nProcessing: {pdf_file.name}")

        try:
            invoice_text = extract_text_from_pdf(str(pdf_file))

            result = analyze_invoice(invoice_text)

            output_file = output_folder / (
                pdf_file.stem + "_result.json"
            )

            with open(output_file, "w", encoding="utf-8") as file:
                json.dump(
                    result.model_dump(),
                    file,
                    indent=4,
                    ensure_ascii=False
                )

            print(f"Saved: {output_file}")

        except Exception as error:
            print(f"Failed: {pdf_file.name}")
            print(error)

# 6. Main Program

def main():

    print("\n===== AI INVOICE ANALYZER =====")

    print("\n1. Enter Invoice Text")
    print("2. Analyze Single PDF")
    print("3. Analyze Multiple PDFs")

    choice = input("\nSelect an option (1, 2 or 3): ")

    try:

        if choice == "1":

            print("\nEnter invoice text.")
            print("Type END when finished.\n")

            invoice_lines = []

            while True:
                line = input()

                if line.strip().upper() == "END":
                    break

                invoice_lines.append(line)

            invoice_text = "\n".join(invoice_lines).strip()

            if not invoice_text:
                print("Invoice text cannot be empty.")
                return

            result = analyze_invoice(invoice_text)

            with open("invoice_result.json", "w", encoding="utf-8") as file:
                json.dump(result.model_dump(), file, indent=4)

            print("\nInvoice analyzed successfully!")
            print(json.dumps(result.model_dump(), indent=4))

        elif choice == "2":

            pdf_path = input("\nEnter PDF path: ").strip().strip('"')

            invoice_text = extract_text_from_pdf(pdf_path)

            print("\nPDF text extracted successfully!")

            result = analyze_invoice(invoice_text)

            with open("invoice_result.json", "w", encoding="utf-8") as file:
                json.dump(result.model_dump(), file, indent=4)

            print("\nInvoice analyzed successfully!")
            print(json.dumps(result.model_dump(), indent=4))

        elif choice == "3":

            folder_path = input(
                "\nEnter invoices folder path: "
            ).strip().strip('"')

            process_multiple_pdfs(folder_path)

        else:

            print("\nInvalid option!")

    except Exception as error:

        print("\nError:", error)


if __name__ == "__main__":
    main()
