
import json
import re
from financial_extraction_agent import checked_result, validate_value
from query_router import route_question


# Step 1: Load financial records

def load_records():
    try:
        with open("microsoft_financial_records.json", encoding="utf-8") as file:
            records = json.load(file)
    except OSError as error:
        raise OSError("Financial records unavailable.") from error
    if not isinstance(records, list) or not all(isinstance(row, dict) for row in records):
        raise ValueError("Expected a list of financial records.")
    return records


COMMAND_PATTERN = (
    r"(revenue growth|net profit margin|"
    r"operating margin|revenue)"
    r"\s+(\d{4})(?:\s+(\d{4}))?"
)


# Step 2: Financial record lookup

def get_financial_record(metric, year, records=None):

    if records is None:
        records = load_records()
    match = None
    for record in records:
        if not isinstance(record, dict) or type(record.get("fiscal_year")) is not int:
            raise ValueError("Invalid financial record.")
        if record.get("metric") != metric or record["fiscal_year"] != year:
            continue
        if record.get("company") != "Microsoft":
            continue
        if match is not None:
            raise ValueError(f"Duplicate metric: {metric}")
        if record.get("unit") != "million USD":
            raise ValueError("Invalid financial unit.")
        if not {"value", "source", "pdf_page"} <= record.keys():
            raise ValueError("Incomplete financial record.")
        match = record

    if match is not None:
        return match

    raise ValueError(
        f"No data found for {metric} in {year}"
    )


def get_financial_value(metric, year):

    record = get_financial_record(metric, year)

    return record["value"]


# Step 3: Format source citations

def format_sources(used_records):

    sources = []

    for record in used_records:

        source = (
            f"{record['source']} | "
            f"PDF page {record['pdf_page']}"
        )

        if source not in sources:
            sources.append(source)

    return "\n".join(sources)


# Step 4: Reusable financial calculation engine

def calculate_financial_answer(command):

    match = re.fullmatch(
        COMMAND_PATTERN,
        command.strip().lower()
    )

    if not match:
        raise ValueError("Invalid financial command.")

    calculation, first_year, second_year = match.groups()

    first_year = int(first_year)

    if second_year:
        second_year = int(second_year)

    records = load_records()
    used_records = []

    if calculation == "revenue growth":

        if second_year is None:
            raise ValueError("Please provide two years.")

        if second_year <= first_year:
            raise ValueError("Enter the earlier year first.")

        old_record = get_financial_record(
            "Total revenue", first_year, records
        )

        new_record = get_financial_record(
            "Total revenue", second_year, records
        )

        old_revenue = old_record["value"]
        new_revenue = new_record["value"]

        validate_value("Total revenue", old_revenue)
        validate_value("Total revenue", new_revenue)

        growth = checked_result((
            (new_revenue - old_revenue)
            / old_revenue
        ) * 100)

        answer = (
            f"Revenue growth from {first_year} "
            f"to {second_year}: {growth:.2f}%"
        )

        used_records.extend([
            old_record,
            new_record
        ])

    else:

        if second_year is not None:
            raise ValueError("Please provide only one year.")

        revenue_record = get_financial_record(
            "Total revenue", first_year, records
        )

        revenue = revenue_record["value"]
        validate_value("Total revenue", revenue)

        used_records.append(revenue_record)

        if calculation == "revenue":

            answer = (
                f"Revenue in {first_year}: "
                f"${revenue:,} million"
            )

        elif calculation == "net profit margin":

            income_record = get_financial_record(
                "Net income", first_year, records
            )

            net_income = income_record["value"]

            validate_value("Net income", net_income)
            margin = checked_result((net_income / revenue) * 100)

            answer = (
                f"Net profit margin in {first_year}: "
                f"{margin:.2f}%"
            )

            used_records.append(income_record)

        elif calculation == "operating margin":

            income_record = get_financial_record(
                "Operating income", first_year, records
            )

            operating_income = income_record["value"]

            validate_value("Operating income", operating_income)
            margin = checked_result((operating_income / revenue) * 100)

            answer = (
                f"Operating margin in {first_year}: "
                f"{margin:.2f}%"
            )

            used_records.append(income_record)

    sources = format_sources(used_records)

    return (
        f"{answer}\n\n"
        f"Sources:\n{sources}"
    )


# Step 5: Standalone interactive application

def main():

    print("\n--- Microsoft Financial Assistant ---")

    print("Company: Microsoft")
    print("Available fiscal years: 2024, 2025, 2026")
    print("Type 'exit' to close.")

    while True:

        question = input(
            "\nAsk a financial question: "
        ).strip()

        if question.lower() == "exit":
            print("Closing financial assistant.")
            break

        if not question:
            continue

        try:

            if re.fullmatch(
                COMMAND_PATTERN,
                question.lower()
            ):
                command = question.lower()

            else:

                print("Understanding your question...")

                command = route_question(question)

            if command is None:
                print("Unsupported financial question.")
                continue

            print("Generated command:", command)

            answer = calculate_financial_answer(command)

            print("\n--- Financial Answer ---")
            print(answer)

        except (
            OSError,
            ValueError,
            KeyError,
            ZeroDivisionError
        ) as error:

            print("Application error:", error)


# Step 6: Execution entry point

if __name__ == "__main__":
    main()
