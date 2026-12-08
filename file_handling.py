
# 1. Ingestion and extraction
with open("report.txt", "r", encoding="utf-8") as file:
    content = file.read()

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
        print("Invalid value for:", key)
        raise SystemExit(1)

    financial_data[key] = value

print(financial_data)

# 3. Completeness validation
required_fields = ["revenue", "expenses", "profit"]
missing_fields = []

for field in required_fields:
    if field not in financial_data:
        missing_fields.append(field)

if missing_fields:
    print("Missing required fields:", missing_fields)
    raise SystemExit(1)

# 4. Business rule validation
revenue = financial_data["revenue"]
expenses = financial_data["expenses"]
profit = financial_data["profit"]

expected_profit = revenue - expenses

if expected_profit == profit:
    print("Validation successful")
else:
    print("Validation failed")
    print("Expected profit:", expected_profit)
    print("Extracted profit:", profit)
