import pandas as pd

df = pd.read_csv(
    "sec_form_d/ml/funding_ml_dataset.csv.gz",
    dtype={"cik": str}
)

print("Dimensions du dataset :", df.shape)

print("\nFeatures :")
print(df.columns.tolist())

print("\nAperçu :")
print(df.head())

print("\nRépartition de la target :")
print(df["target_24m"].value_counts())

print("\nRépartition en pourcentage :")
print(df["target_24m"].value_counts(normalize=True) * 100)