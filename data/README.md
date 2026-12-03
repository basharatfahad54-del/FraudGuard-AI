# Data Directory

## Expected dataset

- **File:** `creditcard.csv`
- **Location:** place the file in this `data/` directory (`data/creditcard.csv`).
- **Source:** Credit Card Fraud Detection dataset (commonly distributed via Kaggle: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). Verify the exact source you used.

## Dataset handling rules

- **Do not commit raw dataset files** to Git by default. `.gitignore` excludes `data/*.csv`.
- Confirm **dataset license/usage terms** and **instructor approval** before using/submitting.
- Do not upload or commit real cardholder information. The Kaggle dataset contains anonymized PCA features (`V1`-`V28`), `Time`, `Amount`, and `Class`.
- Verify dataset shape/schema from the actual file; do not assume statistics.

## Quick verification (after placing file)

From repository root:

```powershell
python -c "import pandas as pd; df=pd.read_csv('data/creditcard.csv'); print(df.shape); print(df.columns.tolist()); print(df['Class'].value_counts())"
```

Expected schema (to verify): `Time, V1..V28, Amount, Class` (31 columns). Target: `Class` 0=legitimate, 1=fraudulent.
