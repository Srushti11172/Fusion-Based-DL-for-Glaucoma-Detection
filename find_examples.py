import pandas as pd
import os

OD_PATH = r"D:\multimodel\ClinicalData\patient_data_od.xlsx"
OS_PATH = r"D:\multimodel\ClinicalData\patient_data_os.xlsx"

def find_examples():
    # Read files
    try:
        od = pd.read_excel(OD_PATH)
        os_ = pd.read_excel(OS_PATH)
    except Exception as e:
        print(f"Error reading excel: {e}")
        return

    # Combine
    od['eye'] = 'od'
    os_['eye'] = 'os'
    df = pd.concat([od, os_], ignore_index=True)
    
    # Normalize columns
    df.columns = [str(c).strip().lower() for c in df.columns]
    
    # Find diagnosis column
    diag_col = None
    for c in df.columns:
        if 'diagnosis' in c or 'label' in c:
            diag_col = c
            break
            
    if not diag_col:
        print("Diagnosis column not found")
        return

    features = ['age', 'iop', 'pachymetry', 'axial_length', 'vf_md']
    
    # Helper to print patient
    def print_patient(row, label_type):
        print(f"\n--- {label_type} Patient ---")
        print(f"ID: {row.get('id', 'N/A')} ({row.get('eye', '')})")
        print(f"Diagnosis: {row[diag_col]}")
        for f in features:
            val = row.get(f, 'N/A')
            # Handle NaN
            if pd.isna(val): val = "0.0 (Missing)"
            print(f"{f}: {val}")
        print(f"Image: RET{str(row.get('id', '')).replace('#','')}{str(row.get('eye', '')).upper()}.jpg")

    # Find Normal (0)
    normal_df = df[df[diag_col] == 0]
    print(f"\n=== NORMAL EXAMPLES ({len(normal_df)} found) ===")
    for i in range(min(3, len(normal_df))):
        print_patient(normal_df.iloc[i], "NORMAL")

    # Find Diseased (1 or 2)
    diseased_df = df[df[diag_col].isin([1, 2])]
    print(f"\n=== DISEASED EXAMPLES ({len(diseased_df)} found) ===")
    for i in range(min(3, len(diseased_df))):
        print_patient(diseased_df.iloc[i], "DISEASED")

if __name__ == "__main__":
    find_examples()
