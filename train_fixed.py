# train_fixed.py
# Full multimodal training script (SavedModel, verbose printing)
# Paths set for user's Windows environment (D:\multimodel)

import os
import random
from glob import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample
from sklearn.metrics import classification_report, roc_auc_score, roc_curve, confusion_matrix
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import Input, Dense, Dropout, BatchNormalization, GlobalAveragePooling2D, concatenate
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
import joblib, json, traceback

# ---------------- USER CONFIG (WINDOWS PATHS) ----------------
IMAGE_DIR = r"D:\multimodel\FundusImages"
OD_PATH   = r"D:\multimodel\ClinicalData\patient_data_od.xlsx"
OS_PATH   = r"D:\multimodel\ClinicalData\patient_data_os.xlsx"
OUT_DIR   = r"D:\multimodel\multimodal_train_test_results_verbose"
os.makedirs(OUT_DIR, exist_ok=True)

IMAGE_SIZE = (320, 320)   # keep same as training pipeline
BATCH_SIZE = 16
EPOCHS = 40 # Increased to 40 for higher accuracy
RANDOM_SEED = 42
TARGET_ACC = 0.90
# -------------------------------------------------------------

# reproducibility
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

# ---------------- Utility: robust matching & labeling ----------------
def list_image_bases(image_dir):
    if not os.path.exists(image_dir):
        return [], set()
    files = sorted([f for f in os.listdir(image_dir) if os.path.isfile(os.path.join(image_dir, f))])
    bases = [os.path.splitext(f)[0].lower() for f in files]
    return files, set(bases)

def generate_candidate_bases(raw):
    r = str(raw).strip().replace("'", "").replace('"', "")
    r_stripped = r.lstrip('#')
    cands = [r_stripped.lower(), ('ret' + r_stripped).lower()]
    if r_stripped.lower().endswith(('od','os')):
        base_no_eye = r_stripped[:-2]; cands += [base_no_eye.lower(), ('ret' + base_no_eye).lower()]
    digits = ''.join(ch for ch in r_stripped if ch.isdigit())
    if digits:
        for z in (3,4,5,6,7):
            cands += [('ret' + digits.zfill(z)).lower(), digits.zfill(z).lower()]
        cands.append(digits.lower())
    if r_stripped.lstrip('0') != r_stripped:
        cands.append(r_stripped.lstrip('0').lower())
    seen, out = set(), []
    for c in cands:
        if c and c not in seen:
            seen.add(c); out.append(c)
    return out

def match_clinical_to_images(df, image_bases):
    id_col = None
    for c in df.columns:
        if 'id' == c.lower() or 'id' in c.lower() or 'case' in c.lower():
            id_col = c; break
    if id_col is None:
        id_col = df.columns[0]
    df['id_raw'] = df[id_col].astype(str).str.strip()
    df['image_base'] = None
    unmatched_ids = []
    for i, raw in enumerate(df['id_raw'].values):
        found = None
        for cand in generate_candidate_bases(raw):
            if cand in image_bases:
                found = cand; break
        if not found:
            for base in image_bases:
                for cand in generate_candidate_bases(raw):
                    if cand in base:
                        found = base; break
                if found: break
        df.at[i, 'image_base'] = found
        if not found:
            unmatched_ids.append(raw)
    df_matched = df[df['image_base'].notna()].reset_index(drop=True)
    return df_matched, unmatched_ids

def safe_read_excel(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Excel file not found: {path}")
    df = pd.read_excel(path, sheet_name=0, header=0)
    df.columns = [str(c).strip().lower() for c in df.columns]
    return df

def create_binary_label_column(df):
    candidates = [c for c in df.columns if c in ('diagnosis','diag','dx','label','disease','result','final_diagnosis')]
    candidates += [c for c in df.columns if ('diag' in c or 'dx' in c or 'disease' in c) and c not in candidates]
    if not candidates:
        for c in df.columns:
            if df[c].dtype.kind in 'biufc' and df[c].nunique() <= 5:
                candidates.append(c)
            elif df[c].dtype == object and 1 < df[c].nunique() <= 5:
                candidates.append(c)
    if not candidates:
        raise RuntimeError("No diagnosis-like column found. Columns: " + ", ".join(df.columns))
    diag_col = None
    for pref in ('diagnosis','diag','dx','label','disease','final_diagnosis','result'):
        if pref in df.columns:
            diag_col = pref; break
    if diag_col is None:
        diag_col = candidates[0]

    def to_binary_label(v):
        if pd.isna(v): return np.nan
        try:
            fv = float(v)
            if fv == 1.0: return 1
            if fv == 0.0: return 0
            if fv == 2.0: return 1
            return int(fv > 0.5)
        except Exception:
            s = str(v).strip().lower()
            if s in ('glaucoma','diseased','disease','positive','yes','y','1'): return 1
            if s in ('normal','healthy','negative','no','n','0'): return 0
            if 'suspect' in s or 'borderline' in s or 'possible' in s: return 1
            digits = ''.join(ch for ch in s if ch.isdigit())
            if digits: return 1 if int(digits) == 1 else 0
            return np.nan

    df['label'] = df[diag_col].apply(to_binary_label)
    df = df[df['label'].notna()].reset_index(drop=True)
    df['label'] = df['label'].astype(int)
    return df, diag_col

def load_and_prepare_clinical(od_path, os_path, image_bases):
    od = safe_read_excel(od_path); os_ = safe_read_excel(os_path)
    od['eye']='od'; os_['eye']='os'
    df = pd.concat([od, os_], ignore_index=True, sort=False)
    matched_df, unmatched_ids = match_clinical_to_images(df, image_bases)
    if len(matched_df) == 0:
        raise RuntimeError("No clinical rows matched images. Check IMAGE_DIR and ID formats.")
    matched_df, diag_col = create_binary_label_column(matched_df)
    return matched_df, unmatched_ids, diag_col

def select_clinical_features(df):
    preferred = ['age','iop','pachymetry','axial_length','vf_md','dioptre_1','dioptre_2','astigmatism']
    available = [c for c in preferred if c in df.columns]
    if len(available) == 0:
        numeric = df.select_dtypes(include=[np.number]).columns.tolist()
        available = [c for c in numeric if c not in ['label']]
    if len(available) == 0:
        raise RuntimeError("No numeric clinical features found.")
    return df[available].fillna(0).astype(np.float32), available

# ---------------- Image loading ----------------
def load_image_path_for_base(image_dir, base):
    for ext in ('.jpg','.jpeg','.png','.bmp','.tif','.tiff'):
        p = os.path.join(image_dir, base + ext)
        if os.path.exists(p): return p
    for f in os.listdir(image_dir) if os.path.exists(image_dir) else []:
        fbase = os.path.splitext(f)[0].lower()
        if base == fbase or base in fbase or fbase in base:
            return os.path.join(image_dir, f)
    return None

def load_images_for_bases(image_dir, bases, target_size=IMAGE_SIZE):
    X=[]; loaded=[]
    failed = []
    for base in bases:
        p = load_image_path_for_base(image_dir, base)
        if p:
            try:
                img = tf.keras.preprocessing.image.load_img(p, target_size=target_size)
                arr = tf.keras.preprocessing.image.img_to_array(img)/255.0
                X.append(arr); loaded.append(base)
            except Exception as e:
                failed.append((base, p, str(e)))
        else:
            failed.append((base, None, "path_not_found"))
    return np.array(X,dtype=np.float32), loaded, failed

# ---------------- Balance ----------------
def balance_by_upsampling(X_img, X_clin, y):
    y = np.array(y).astype(int)
    idx_pos = np.where(y==1)[0]; idx_neg = np.where(y==0)[0]
    if len(idx_pos)==0 or len(idx_neg)==0: return X_img, X_clin, y
    if len(idx_pos) < len(idx_neg):
        up = resample(idx_pos, replace=True, n_samples=len(idx_neg), random_state=RANDOM_SEED)
        idxs = np.concatenate([idx_neg, up])
    else:
        up = resample(idx_neg, replace=True, n_samples=len(idx_pos), random_state=RANDOM_SEED)
        idxs = np.concatenate([idx_pos, up])
    np.random.RandomState(RANDOM_SEED).shuffle(idxs)
    return X_img[idxs], X_clin[idxs], y[idxs]

# ---------------- Model (multimodal) ----------------
def build_multimodal_model(n_clinical, image_shape, backbone_trainable=False):
    # Ensure inputs are standard python types
    n_clinical = int(n_clinical)
    image_shape = tuple(int(x) for x in image_shape)
    
    clin_in = Input(shape=(n_clinical,), name='clinical_input')
    x = Dense(256, activation='relu')(clin_in); x = BatchNormalization()(x); x = Dropout(0.4)(x)
    x = Dense(128, activation='relu')(x)

    base = EfficientNetB0(include_top=False, input_shape=image_shape, weights='imagenet')
    base.trainable = backbone_trainable

    img_in = Input(shape=image_shape, name='image_input')
    y = base(img_in, training=False)
    y = GlobalAveragePooling2D()(y)
    y = Dense(256, activation='relu')(y)

    merged = concatenate([x, y])
    z = Dense(256, activation='relu')(merged); z = Dropout(0.5)(z)
    z = Dense(128, activation='relu')(z)
    out = Dense(1, activation='sigmoid', name='out')(z)

    model = Model(inputs=[clin_in, img_in], outputs=out, name='multimodal_model')
    model.compile(optimizer=Adam(1e-4), loss='binary_crossentropy', metrics=['accuracy'])
    return model, base

# ---------------- train/eval helpers ----------------
def evaluate_and_report(model, test_ds):
    y_true = []
    y_prob = []
    for batch in test_ds:
        inputs, labels = batch
        y_true.append(labels.numpy())
        y_prob.append(model.predict(inputs).ravel())
    y_true = np.concatenate(y_true)
    y_prob = np.concatenate(y_prob)
    y_pred = (y_prob >= 0.5).astype(int)
    print("\nTest classification report:\n", classification_report(y_true, y_pred, target_names=['normal','diseased']))
    try:
        auc_val = roc_auc_score(y_true, y_prob)
        print(f"Test ROC AUC: {auc_val:.4f}")
    except Exception as e:
        print("ROC AUC could not be computed:", e)
    cm = confusion_matrix(y_true, y_pred)
    print("Confusion Matrix (test):\n", cm)
    return {'test_acc': float((y_pred == y_true).mean()), 'y_true': y_true, 'y_prob': y_prob}

# ---------------- Main flow ----------------
def main():
    try:
        files, image_bases = list_image_bases(IMAGE_DIR)
        print("\n=== IMAGE DIRECTORY SUMMARY ===")
        print("IMAGE_DIR:", IMAGE_DIR)
        print("Total image files found:", len(files))

        print("\n=== LOADING CLINICAL FILES ===")
        od = safe_read_excel(OD_PATH)
        os_ = safe_read_excel(OS_PATH)
        
        od['eye']='od'; os_['eye']='os'
        df_all = pd.concat([od, os_], ignore_index=True, sort=False)
        print("Combined clinical rows:", df_all.shape[0])

        print("\n=== MATCHING CLINICAL TO IMAGES ===")
        matched_df, unmatched_ids = match_clinical_to_images(df_all, image_bases)
        print("Matched clinical rows:", matched_df.shape[0])

        if matched_df.shape[0] == 0:
            raise RuntimeError("No clinical rows matched images.")

        matched_df_labeled, diag_col = create_binary_label_column(matched_df)
        print("\nDiagnosis column used:", diag_col)
        print("Rows after labeling:", matched_df_labeled.shape[0])

        clinical_df, features = select_clinical_features(matched_df_labeled)
        print("\n=== CLINICAL FEATURE SELECTION ===")
        print("Selected features:", features)

        print("\n=== LOADING IMAGES FOR MATCHED ROWS ===")
        bases_order = matched_df_labeled['image_base'].str.lower().tolist()
        X_images, loaded, failed_loads = load_images_for_bases(IMAGE_DIR, bases_order, target_size=IMAGE_SIZE)
        print("Images loaded:", len(loaded))

        # Filter clinical rows to only those loaded
        mask = matched_df_labeled['image_base'].str.lower().isin(loaded)
        df_final = matched_df_labeled[mask].reset_index(drop=True)
        clinical_df_final = clinical_df.loc[mask].reset_index(drop=True)
        labels = df_final['label'].values.astype(int)
        print("\nFinal samples after alignment:", len(labels))

        # scaler and clinical matrix
        scaler = StandardScaler()
        X_clin = scaler.fit_transform(clinical_df_final.values.astype(np.float32))
        # reload images in exact order
        X_images, loaded2, _ = load_images_for_bases(IMAGE_DIR, df_final['image_base'].str.lower().tolist(), target_size=IMAGE_SIZE)
        
        # balance classes
        X_img_bal, X_clin_bal, y_bal = balance_by_upsampling(X_images, X_clin, labels)
        print("\n=== CLASS BALANCING ===")
        unique, counts = np.unique(y_bal, return_counts=True)
        print("Balanced counts:", dict(zip(unique, counts)))

        # Train / Test split (90% train, 10% test)
        Xc_train, Xc_test, Xi_train, Xi_test, y_train, y_test = train_test_split(
            X_clin_bal, X_img_bal, y_bal, test_size=0.10, random_state=RANDOM_SEED, stratify=y_bal)
        print("\n=== TRAIN/TEST SPLIT ===")
        print("Train clinical shape:", Xc_train.shape, "Train images shape:", Xi_train.shape)

        # build tf.data paired datasets (augment on train)
        def pack_dict(clin_img, label):
            clin, img = clin_img
            return ({'clinical_input': clin, 'image_input': img}, label)

        def augment_fn(clin_img, label):
            clin, img = clin_img
            img = tf.image.random_flip_left_right(img)
            img = tf.image.random_flip_up_down(img)
            img = tf.image.random_brightness(img, max_delta=0.12)
            img = tf.image.random_contrast(img, 0.8, 1.2)
            img = tf.clip_by_value(img, 0.0, 1.0)
            return ({'clinical_input': clin, 'image_input': img}, label)

        train_pairs = tf.data.Dataset.from_tensor_slices(((Xc_train, Xi_train), y_train))
        test_pairs  = tf.data.Dataset.from_tensor_slices(((Xc_test, Xi_test), y_test))

        train_ds = train_pairs.map(augment_fn, num_parallel_calls=tf.data.AUTOTUNE).shuffle(1024, seed=RANDOM_SEED).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
        test_ds  = test_pairs.map(pack_dict, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

        # build multimodal model (frozen backbone initially)
        # FIX: Explicit int casting
        n_clin_in = int(Xc_train.shape[1])
        img_shape_in = (int(Xi_train.shape[1]), int(Xi_train.shape[2]), int(Xi_train.shape[3]))
        
        model, backbone = build_multimodal_model(n_clin_in, img_shape_in, backbone_trainable=False)
        model.summary()

        # Train for fixed epochs (no validation)
        print(f"\nStarting training for {EPOCHS} epochs...")
        model.fit(train_ds, epochs=EPOCHS, verbose=1)

        # Evaluate
        print("\n=== EVALUATION ===")
        loss_te, acc_te = model.evaluate(test_ds, verbose=0)
        print(f"Test  Accuracy: {acc_te:.4f} (loss {loss_te:.4f})")

        # save final model (SavedModel + H5 no optimizer + scaler + features)
        try:
            saved_dir = os.path.join(OUT_DIR, "multimodal_train_test_final_savedmodel")
            model.save(saved_dir, save_format="tf")
            print("Saved SavedModel to:", saved_dir)
        except Exception as e:
            print("SavedModel save failed:", e)
            traceback.print_exc()

        try:
            h5_path = os.path.join(OUT_DIR, "multimodal_train_test_final_noopt.h5")
            model.save(h5_path, include_optimizer=False)
            print("Saved HDF5 (no optimizer) to:", h5_path)
        except Exception as e:
            print("HDF5 (no optimizer) save failed:", e)
            traceback.print_exc()

        try:
            joblib.dump(scaler, os.path.join(OUT_DIR, "scaler.joblib"))
            with open(os.path.join(OUT_DIR, "features.json"), "w") as f:
                json.dump(features, f)
            print("Saved scaler and features to:", OUT_DIR)
        except Exception as e:
            print("Saving scaler/features failed:", e)
            traceback.print_exc()

        print("\nDone. Results saved in", OUT_DIR)

    except Exception as e:
        print("Fatal error during main():", e)
        traceback.print_exc()

if __name__ == "__main__":
    main()
