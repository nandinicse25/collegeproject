"""
Verinews-X: Dataset Preparation Script (dataset/prepare_data.py)

Merges True.csv and Fake.csv into a unified, cleaned dataset (news_data.csv).
- Labels True.csv rows as 'REAL'
- Labels Fake.csv rows as 'FAKE'
- Filters out empty/blank news text and duplicate rows
- Keeps only 'title', 'text', and 'label' columns
- Preserves the original True.csv and Fake.csv files untouched
"""

import os
import sys
import pandas as pd

DATASET_DIR = os.path.abspath(os.path.dirname(__file__))
TRUE_CSV = os.path.join(DATASET_DIR, 'True.csv')
FAKE_CSV = os.path.join(DATASET_DIR, 'Fake.csv')
OUTPUT_CSV = os.path.join(DATASET_DIR, 'news_data.csv')


def prepare_dataset():
    print("=" * 65)
    print("  VERINEWS-X: DATASET PREPARATION & CONSOLIDATION")
    print("=" * 65)

    # 1. Verify existence of source files
    if not os.path.isfile(TRUE_CSV):
        raise FileNotFoundError(f"Source file not found: {TRUE_CSV}")
    if not os.path.isfile(FAKE_CSV):
        raise FileNotFoundError(f"Source file not found: {FAKE_CSV}")

    print(f"\n[1/5] Loading source files...")
    print(f"  Reading True.csv  from: {TRUE_CSV}")
    df_true = pd.read_csv(TRUE_CSV)
    print(f"    -> True rows loaded: {len(df_true):,}")

    print(f"  Reading Fake.csv  from: {FAKE_CSV}")
    df_fake = pd.read_csv(FAKE_CSV)
    print(f"    -> Fake rows loaded: {len(df_fake):,}")

    # 2. Add ground-truth labels
    print("\n[2/5] Assigning ground-truth classification labels...")
    df_true['label'] = 'REAL'
    df_fake['label'] = 'FAKE'

    # 3. Combine datasets and retain required columns
    print("\n[3/5] Combining datasets and selecting required columns (title, text, label)...")
    df_combined = pd.concat([df_true, df_fake], ignore_index=True)
    df_combined = df_combined[['title', 'text', 'label']]
    initial_count = len(df_combined)
    print(f"  Total combined rows before cleaning: {initial_count:,}")

    # 4. Remove empty and duplicate rows
    print("\n[4/5] Cleansing empty values and duplicate records...")
    # Strip whitespace
    df_combined['title'] = df_combined['title'].fillna('').astype(str).str.strip()
    df_combined['text'] = df_combined['text'].fillna('').astype(str).str.strip()

    # Drop rows where text is blank or placeholder
    empty_mask = (df_combined['text'] == '') | (df_combined['text'].str.lower() == 'nan')
    empty_count = empty_mask.sum()
    df_clean = df_combined[~empty_mask].copy()

    # Drop duplicate records based on article body and title
    before_dup_count = len(df_clean)
    df_clean = df_clean.drop_duplicates(subset=['title', 'text'], keep='first')
    dup_count = before_dup_count - len(df_clean)

    # Shuffle rows to ensure well-distributed real/fake samples
    df_clean = df_clean.sample(frac=1.0, random_state=42).reset_index(drop=True)

    print(f"  Empty text rows removed:     {empty_count:,}")
    print(f"  Duplicate articles removed:   {dup_count:,}")
    print(f"  Final clean dataset size:     {len(df_clean):,}")

    # 5. Save to news_data.csv
    print(f"\n[5/5] Saving consolidated dataset to: {OUTPUT_CSV}")
    df_clean.to_csv(OUTPUT_CSV, index=False, encoding='utf-8')
    file_size_mb = os.path.getsize(OUTPUT_CSV) / (1024 * 1024)

    # Verification summary
    real_count = (df_clean['label'] == 'REAL').sum()
    fake_count = (df_clean['label'] == 'FAKE').sum()
    total_count = len(df_clean)

    print("\n" + "=" * 65)
    print("  DATASET CONSOLIDATION COMPLETE & VERIFIED")
    print("=" * 65)
    print(f"  Output File:        {OUTPUT_CSV}")
    print(f"  File Size:          {file_size_mb:.2f} MB")
    print(f"  Total Records:      {total_count:,}")
    print(f"  Columns Saved:      {list(df_clean.columns)}")
    print(f"  REAL News Count:    {real_count:,} ({real_count / total_count * 100:.2f}%)")
    print(f"  FAKE News Count:    {fake_count:,} ({fake_count / total_count * 100:.2f}%)")
    print("=" * 65 + "\n")


if __name__ == '__main__':
    try:
        prepare_dataset()
    except Exception as e:
        print(f"\n[ERROR] Failed to prepare dataset: {e}", file=sys.stderr)
        sys.exit(1)

