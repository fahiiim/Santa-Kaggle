import pandas as pd

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

df = pd.read_csv('data/practice_puzzles.csv')
print("Family counts in practice puzzles:")
print(df['family'].value_counts())
print("\nDesign tier counts:")
print(df['design_tier'].value_counts())
print("\nLower bounds by family:")
print(df.groupby('family')['lower_bound'].describe())
