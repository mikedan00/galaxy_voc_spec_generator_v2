from pathlib import Path
import pandas as pd

OUTPUT_DIR = Path('outputs')
OUTPUT_DIR.mkdir(exist_ok=True)

def save_dataframe(df: pd.DataFrame, filename: str) -> Path:
    path = OUTPUT_DIR / filename
    if filename.endswith('.xlsx'):
        df.to_excel(path, index=False)
    else:
        df.to_csv(path, index=False, encoding='utf-8-sig')
    return path

def save_text(text: str, filename: str) -> Path:
    path = OUTPUT_DIR / filename
    path.write_text(text, encoding='utf-8')
    return path
