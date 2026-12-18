
import json


REQUIRED_METRICS = [
    "Total revenue",
    "Operating income",
    "Net income"
]


def extract_financial_data(year):

    with open(
        "microsoft_financial_records.json",
        "r",
        encoding="utf-8"
    ) as file:

        records = json.load(file)

    financial_data = {}
    sources = []

    for record in records:

        if record["company"] != "Microsoft":
            continue

        if record["fiscal_year"] != year:
            continue

        metric = record["metric"]

        if metric not in REQUIRED_METRICS:
            continue

        if metric in financial_data:
            raise ValueError(
                f"Duplicate metric: {metric}"
            )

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
