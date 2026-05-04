import pandas as pd
import os

OD_PATH = r"D:\multimodel\ClinicalData\patient_data_od.xlsx"
OS_PATH = r"D:\multimodel\ClinicalData\patient_data_os.xlsx"

def find_normal_patient():
    # Read files
    try:
        od = pd.read_excel(OD_PATH)
        os_ = pd.read_excel(OS_PATH)
    except Exception as e:
        print(f"Error reading excel: {e}")
        return

    # Combine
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

    print(f"Diagnosis column: {diag_col}")
    
    # Find Normal rows (diagnosis == 0)
    normal_df = df[df[diag_col] == 0]
    
    if len(normal_df) > 0:
        print(f"\n=== FOUND {len(normal_df)} NORMAL PATIENTS ===")
        print("Here are the first 5:")
        
        features = ['age', 'iop', 'pachymetry', 'axial_length', 'vf_md']
        
        for i in range(min(5, len(normal_df))):
            row = normal_df.iloc[i]
            print(f"\n--- Patient {i+1} ---")
            print(f"ID: {row.get('id', 'N/A')}")
            for f in features:
                print(f"{f}: {row.get(f, 'N/A')}")
    else:
        print("No patient with diagnosis == 0 found.")

if __name__ == "__main__":
    find_normal_patient()
