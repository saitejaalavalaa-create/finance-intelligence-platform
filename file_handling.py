
import logging

# Configure logging
logging.basicConfig(
    filename="pipeline.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    encoding="utf-8"
)

logging.info("Financial document processing started")

# 1. Ingestion and extraction
with open("report.txt", "r", encoding="utf-8") as file:
    content = file.read()

logging.info("Document extraction completed")

# 2. Cleaning and transformation
financial_data = {}

for line in content.splitlines():
    if not line.strip():
        continue

    key, value = line.split(":", 1)
    key = key.strip().lower()

    try:
        value = int(value.strip())
    except ValueError:
        logging.error("Invalid numeric value for: %s", key)
        print("Invalid value for:", key)
        raise SystemExit(1)

    financial_data[key] = value

logging.info("Data transformation completed")

print(financial_data)

# 3. Completeness validation
required_fields = ["revenue", "expenses", "profit"]
missing_fields = []

for field in required_fields:
    if field not in financial_data:
        missing_fields.append(field)

if missing_fields:
    logging.error("Missing required fields: %s", missing_fields)
    print("Missing required fields:", missing_fields)
    raise SystemExit(1)

# 4. Business rule validation
revenue = financial_data["revenue"]
expenses = financial_data["expenses"]
profit = financial_data["profit"]

expected_profit = revenue - expenses

if expected_profit == profit:
    logging.info("Validation successful")
    print("Validation successful")
else:
    logging.error("Financial consistency validation failed")
    print("Validation failed")
    print("Expected profit:", expected_profit)
    print("Extracted profit:", profit)
    raise SystemExit(1)

logging.info("Document processing completed successfully")


# 5. Information retrieval and answer generation

question = input("Ask a financial question: ")

question = question.lower().replace("?", "")

words = question.split()

matched_fields = []

for field in financial_data:
    if field in words:
        matched_fields.append(field)

if len(matched_fields) == 1:
    field = matched_fields[0]
    answer = financial_data[field]

    print(f"The {field} is ${answer:,}")
    print("Source: report.txt")

    logging.info("Answer generated for: %s", field)

elif len(matched_fields) > 1:
    print("Please ask about one financial field at a time.")

else:
    print("Information not available in the document.")
    logging.warning("No matching financial field found")
