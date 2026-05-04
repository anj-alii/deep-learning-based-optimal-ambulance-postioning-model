import pandas as pd

# Load the dataset
file_path = "c:/Users/t470p/Desktop/vignan/amb/AccidentsBig.csv"

# Read the first few rows to understand the structure
df = pd.read_csv(file_path, nrows=5)
print("Dataset columns:", df.columns.tolist())

# Now read the city columns with proper chunking for large files
city_columns = ['Local_Authority_(District)', 'Local_Authority_(Highway)']
unique_cities = set()

# Process the file in chunks to handle large size
chunk_size = 10000
for chunk in pd.read_csv(file_path, usecols=city_columns, chunksize=chunk_size):
    # Clean and add cities from both columns
    for col in city_columns:
        unique_cities.update(chunk[col].dropna().unique())

# Convert to sorted list
unique_cities = sorted([str(city).strip() for city in unique_cities if str(city).strip() != ''])

print(f"\nFound {len(unique_cities)} unique cities/districts:")
for i, city in enumerate(unique_cities, 1):
    print(f"{i}. {city}")

# Save to a text file for reference
with open('available_cities.txt', 'w', encoding='utf-8') as f:
    f.write("\n".join(unique_cities))

print("\nList of cities has been saved to 'available_cities.txt'")