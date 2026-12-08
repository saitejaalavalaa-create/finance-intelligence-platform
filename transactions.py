transactions = [5000, 12000, 3000]

total = sum(transactions)
print("Total spending:$", total)

transaction = {
    "transaction_id": "TXN001",
    "customer": "John",
    "amount": 5000,
    "currency": "USD",
    "status": "Completed"
}

print(transaction)


# List containing multiple banking transactions

bank_transactions = [
    {
        "transaction_id": "TXN001",
        "customer": "John",
        "amount": 5000,
        "status": "Completed"
    },
    {
        "transaction_id": "TXN002",
        "customer": "Sarah",
        "amount": 12000,
        "status": "Pending"
    },
    {
        "transaction_id": "TXN003",
        "customer": "Mike",
        "amount": 3000,
        "status": "Completed"
    }
]

# Access the first transaction
print(bank_transactions[0])

# Access the second customer's name
print(bank_transactions[1]["customer"])

# Access the third transaction amount
print(bank_transactions[2]["amount"])


# Start the completed payment total at zero
completed_total = 0

# Go through each banking transaction
for transaction in bank_transactions:

    # Check whether the payment is completed
    if transaction["status"] == "Completed":

        # Add its amount to the total
        completed_total = completed_total + transaction["amount"]

# Display the final result
print("Completed payment total: $", completed_total)