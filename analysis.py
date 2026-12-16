
import pandas as pd

# 1. Load dataset
df = pd.read_csv("weather_dataset.csv")

# 2. Display first 5 records
print("\nFIRST 5 RECORDS")
print(df.head())

# 3. Display last 5 records
print("\nLAST 5 RECORDS")
print(df.tail())

# 4. Dataset dimensions
print("\nDATASET SHAPE")
print(df.shape)

# 5. Column information
print("\nDATASET INFORMATION")
df.info()

# 6. Statistical summary
print("\nSTATISTICAL SUMMARY")
print(df.describe())

# 7. Missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# 8. Duplicate records
print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())

# 9. Column names
print("\nCOLUMN NAMES")
print(df.columns.tolist())
