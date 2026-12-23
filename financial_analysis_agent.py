
import json

from financial_extraction_agent import (
    REQUIRED_METRICS, checked_result, validate_value, extract_financial_data
)


def analyze_financial_data(
    current_result,
    previous_result
):

    # Validate extraction results

    if current_result["status"] != "success":

        return {
            "status": "failed",
            "message": "Current year data is incomplete."
        }

    if previous_result["status"] != "success":

        return {
            "status": "failed",
            "message": "Previous year data is incomplete."
        }

    if not current_result["company"] == previous_result["company"] == "Microsoft":

        raise ValueError("Company mismatch.")

    if not current_result["unit"] == previous_result["unit"] == "million USD":

        raise ValueError("Financial unit mismatch.")

    if current_result["fiscal_year"] != (
        previous_result["fiscal_year"] + 1
    ):

        raise ValueError("Expected consecutive fiscal years.")

    # Access extracted financial data

    current = current_result["financial_data"]

    previous = previous_result["financial_data"]

    for data in (current, previous):
        for metric in REQUIRED_METRICS:
            validate_value(metric, data[metric])

    current_revenue = current["Total revenue"]

    previous_revenue = previous["Total revenue"]

    operating_income = current["Operating income"]

    net_income = current["Net income"]

    # Calculate revenue growth

    revenue_growth = (
        (current_revenue - previous_revenue)
        / previous_revenue
    ) * 100

    # Calculate operating margin

    operating_margin = (
        operating_income / current_revenue
    ) * 100

    # Calculate net profit margin

    net_profit_margin = (
        net_income / current_revenue
    ) * 100

    # Calculate previous year margins

    previous_operating_margin = (
        previous["Operating income"]
        / previous_revenue
    ) * 100

    previous_net_profit_margin = (
        previous["Net income"]
        / previous_revenue
    ) * 100

    # Calculate margin changes

    operating_margin_change = (
        operating_margin
        - previous_operating_margin
    )

    net_profit_margin_change = (
        net_profit_margin
        - previous_net_profit_margin
    )

    for value in (
        current_revenue - previous_revenue, revenue_growth,
        operating_margin, net_profit_margin, previous_operating_margin,
        previous_net_profit_margin, operating_margin_change, net_profit_margin_change
    ):
        checked_result(value)

    # Return structured analysis

    return {
        "status": "success",
        "company": current_result["company"],
        "fiscal_year": current_result["fiscal_year"],
        "comparison_year": previous_result["fiscal_year"],
        "unit": current_result["unit"],

        "financial_metrics": {

            "revenue": current_revenue,

            "previous_revenue": previous_revenue,

            "revenue_increase": (
                current_revenue - previous_revenue
            ),

            "operating_income": operating_income,

            "net_income": net_income,

            "revenue_growth_pct": round(
                revenue_growth, 2
            ),

            "operating_margin_pct": round(
                operating_margin, 2
            ),

            "net_profit_margin_pct": round(
                net_profit_margin, 2
            ),

            "previous_operating_margin_pct": round(
                previous_operating_margin, 2
            ),

            "previous_net_profit_margin_pct": round(
                previous_net_profit_margin, 2
            ),

            "operating_margin_change_pp": round(
                operating_margin_change, 2
            ),

            "net_profit_margin_change_pp": round(
                net_profit_margin_change, 2
            )
        },

        "sources": {
            "current_year": current_result["sources"],
            "previous_year": previous_result["sources"]
        }
    }


if __name__ == "__main__":

    current_data = extract_financial_data(2026)

    previous_data = extract_financial_data(2025)

    result = analyze_financial_data(
        current_data,
        previous_data
    )

    print(json.dumps(result, indent=4))
