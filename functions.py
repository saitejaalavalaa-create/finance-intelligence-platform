def calculate_total(transactions):
    total = 0
    for amount in transactions:
        total = total + amount
    return(total)
customer_1 = [5000,3000,2000]
customer_2= [1000,4000,6000]
print(calculate_total(customer_1))
print(calculate_total(customer_2))
