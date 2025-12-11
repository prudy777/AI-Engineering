# === PYTHON FUNDAMENTALS TEST ===
# Run: python test.py

# ---------- Part 1: Variables, loops, functions ----------
# test 1
temperature = int(input("What's your temperature: "))
if temperature > 30:
    print("It's a hot day")
else:
    print("Cool weather 🌤️")

# test 2 (even numbers on one line, comma-separated)
for i in range(1, 11):
    print(i * 2, end="," if i < 10 else "\n")

# test 3
def square_sum(a, b):
    return a * a + b * b

my_square_sum = square_sum(int(input("Enter first number: ")), int(input("Enter second number: ")))
print(f"The sum of squares is: {my_square_sum}")

# ---------- Part 2: Lists vs NumPy arrays ----------
import numpy as np

# test 4 (tuple * 2 repeats the sequence — that’s expected)
numbers = (1, 2, 3, 4, 5)
multiplied_numbers = numbers * 2
print(f"Result (tuple * 2 repeats): {multiplied_numbers}")

# test 5 (NumPy array * 2 does element-wise multiplication)
numbers_arr = np.array([1, 2, 3, 4, 5])
multiplied_arr = numbers_arr * 2
print(f"Resulting Array (element-wise * 2): {multiplied_arr}")

# test 6
x = np.array([1, 3, 4, 2])
y = np.array([5, 6, 7, 8])
print(f"Sum of two arrays: {x + y}")
print(f"Multiplication of two arrays: {x * y}")
print(f"The Mean of x array: {x.mean()}")

# ---------- Part 3: Pandas + your local CSV ----------
import pandas as pd
from pathlib import Path

CSV_PATH = Path("/Users/progressive/Downloads/AI Engineering/student.csv")

try:
    df = pd.read_csv(CSV_PATH)
except FileNotFoundError:
    raise SystemExit(f"CSV not found at: {CSV_PATH}")

print("\nRaw columns:", list(df.columns))

# normalize columns for safety
df.columns = (
    df.columns
      .str.encode("utf-8", "ignore").str.decode("utf-8", "ignore")
      .str.strip().str.lower().str.replace(" ", "_", regex=False)
)
print("Normalized columns:", list(df.columns))

print("\nFirst 3 rows:\n", df.head(3))

# guard check
expected = {"name", "age", "score", "city"}
missing = expected - set(df.columns)
if missing:
    raise SystemExit(f"Missing expected columns: {missing}. Available: {list(df.columns)}")

# test 8 — unique cities (FIX: use 'city', not 'special')
print("\nUnique cities:")
print(df["city"].unique())
print("Number of unique cities:", df["city"].nunique())

# test 9 — average score for Lagos (case-insensitive, trims spaces)
lagos_mask = df["city"].astype(str).str.strip().str.casefold() == "lagos"
avg_score = df.loc[lagos_mask, "score"].mean()
print(f"\nAverage score of students from Lagos: {avg_score:.2f}")

# test 10 — students with score > 85
high_scores = df[df["score"] > 85]
print(f"\nStudents with score > 85: {len(high_scores)}")
print(high_scores)
