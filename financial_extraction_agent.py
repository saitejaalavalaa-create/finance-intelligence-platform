
import json
import math


REQUIRED_METRICS = [
    "Total revenue",
    "Operating income",
    "Net income"
]


def validate_value(metric, value):
    try:
        valid = type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"Invalid value for {metric}.")
    if metric == "Total revenue" and value <= 0:
        raise ValueError("Revenue must be positive.")


def checked_result(value):
    try:
        if math.isfinite(value):
            return value
    except OverflowError:
        pass
    raise ValueError("Non-finite financial result.")


def extract_financial_data(year):

    with open(
        "microsoft_financial_records.json",
        "r",
        encoding="utf-8"
    ) as file:

        records = json.load(file)

    if not isinstance(records, list):
        raise ValueError("Expected a list of financial records.")

    financial_data = {}
    sources = []

    for record in records:

        if not isinstance(record, dict) or type(record.get("fiscal_year")) is not int:
            raise ValueError("Invalid financial record.")
        if not isinstance(record.get("company"), str):
            raise ValueError("Missing company.")
        if record["company"] != "Microsoft":
            continue

        if record["fiscal_year"] != year:
            continue

        if not {"metric", "value", "source", "pdf_page"} <= record.keys():
            raise ValueError("Incomplete financial record.")
        metric = record["metric"]

        if metric not in REQUIRED_METRICS:
            continue

        if metric in financial_data:
            raise ValueError(
                f"Duplicate metric: {metric}"
            )

        if record.get("unit") != "million USD":
            raise ValueError("Invalid financial unit.")
        validate_value(metric, record["value"])
        financial_data[metric] = record["value"]

        sources.append({
            "metric": metric,
            "source": record["source"],
            "pdf_page": record["pdf_page"]
        })

    missing_metrics = [
        metric
        for metric in REQUIRED_METRICS
        if metric not in financial_data
    ]

    if missing_metrics:

        return {
            "status": "incomplete",
            "company": "Microsoft",
            "fiscal_year": year,
            "financial_data": financial_data,
            "missing_metrics": missing_metrics,
            "sources": sources
        }

    return {
        "status": "success",
        "company": "Microsoft",
        "fiscal_year": year,
        "unit": "million USD",
        "financial_data": financial_data,
        "sources": sources
    }


if __name__ == "__main__":

    result = extract_financial_data(2026)

    print(json.dumps(result, indent=4))
