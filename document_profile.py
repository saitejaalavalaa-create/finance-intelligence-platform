from pypdf import PdfReader
from pathlib import Path
import re
import json

file_path = Path("data/microsoft_2026.pdf")

reader = PdfReader(file_path)

print("Document name:", file_path.name)
print("Total pages:", len(reader.pages))
print("File size in MB:", round(
    file_path.stat().st_size / (1024 * 1024), 2
))

print("\n--- First Page Preview ---")

text = reader.pages[0].extract_text() or ""

print(text[:1500])

print("\n--- Page-wise Text Analysis ---")

readable_pages = 0
empty_pages = 0

for page_number, page in enumerate(
    reader.pages, start=1
):
    text = page.extract_text() or ""
    text = text.strip()

    character_count = len(text)

    if character_count == 0:
        empty_pages += 1
        status = "EMPTY"
    else:
        readable_pages += 1
        status = "READABLE"

    print(
        f"Page {page_number}: "
        f"{character_count} characters - {status}"
    )

print("\n--- Document Summary ---")
print("Total pages:", len(reader.pages))
print("Readable pages:", readable_pages)
print("Empty pages:", empty_pages)
print("\n--- Financial Statement Detection ---")
layout_text = ""
for page_number, page in enumerate(
    reader.pages, start=1
):
    text = page.extract_text() or ""

    normalized_text = " ".join(text.lower().split())

    if (
        "income statements" in normalized_text
        and "total revenue" in normalized_text
        and "net income" in normalized_text
    ):
        print("Possible income statement found!")
        print("PDF page number:", page_number)

        print("\n--- Plain Text Extraction ---")
        print(text)

        print("\n--- Layout Text Extraction ---")
        layout_text = page.extract_text(
            extraction_mode="layout"
        )

        print(layout_text)

        break
else:
    print("Income statement not found.")

print("\n--- Structured Financial Extraction ---")

if not layout_text.strip():
    raise SystemExit("No income statement text found.")

# Step 1: Extract financial years

years = []

for line in layout_text.splitlines():

    if line.strip().startswith(
        "(In millions, except per share amounts)"
    ):
        years = [
            int(year)
            for year in re.findall(r"\b\d{4}\b", line)
        ]

        break

if len(years) != 3 or len(set(years)) != 3:
    raise ValueError("Unexpected reporting years.")

print("Extracted years:", years)

# Step 2: Define required financial metrics

metrics = [
    "Total revenue",
    "Operating income",
    "Net income"
]

financial_records = []

# Step 3: Extract financial values

for line in layout_text.splitlines():

    line = line.strip()

    for metric in metrics:

        if line.startswith(metric + " "):

            values_text = line[len(metric):]

            values_text = values_text.replace("$", "")

            values = values_text.split()

            if len(values) != len(years):
                raise ValueError(
                    f"Column count mismatch: {metric}"
                )

            # Step 4: Map years to values

            for year, value in zip(years, values):

                record = {
                    "company": "Microsoft",
                    "metric": metric,
                    "fiscal_year": year,
                    "value": int(value.replace(",", "")),
                    "unit": "million USD",
                    "source": file_path.name,
                    "pdf_page": page_number
                }

                financial_records.append(record)

# Step 5: Display structured records

for record in financial_records:
    print(record)

print("Total financial records:", len(financial_records))
print("\n--- Financial Data Validation ---")

expected_keys = set()

for metric in metrics:
    for year in years:
        expected_keys.add((metric, year))

seen_keys = set()

for record in financial_records:

    key = (
        record["metric"],
        record["fiscal_year"]
    )

    if key in seen_keys:
        raise ValueError(
            f"Duplicate financial record: {key}"
        )

    seen_keys.add(key)

    if type(record["value"]) is not int:
        raise ValueError(
            f"Invalid financial value: {key}"
        )

missing_keys = expected_keys - seen_keys
unexpected_keys = seen_keys - expected_keys

if missing_keys:
    raise ValueError(
        f"Missing financial records: {missing_keys}"
    )

if unexpected_keys:
    raise ValueError(
        f"Unexpected financial records: {unexpected_keys}"
    )

print("Expected records:", len(expected_keys))
print("Actual records:", len(financial_records))
print("Duplicate check: Passed")
print("Completeness check: Passed")
print("Data type check: Passed")
print("Validation successful.")

# Save validated financial data

with open(
    "microsoft_financial_records.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        financial_records,
        file,
        indent=4,
        ensure_ascii=False
    )

print("Financial records saved successfully.")
