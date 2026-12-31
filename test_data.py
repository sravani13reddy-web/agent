import pandas as pd

# Read internship dataset
df = pd.read_csv("internship_data.csv")

# Display first 5 records
print("INTERNSHIP DATA:")
print(df.head())

# Display dataset information
print("\nDATASET SHAPE:")
print(df.shape)

# Find duplicate records
print("\nDUPLICATE RECORDS:")
print(df[df.duplicated()])

# Find missing approvals
print("\nMISSING APPROVALS:")
print(df[df["supervisor_approval"].isna()])