import matplotlib
matplotlib.use('Agg')  # Backend sin pantalla: guarda graficos sin abrirlos
import os
import glob
import warnings
import re
from datetime import datetime

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.signal import savgol_filter
from scipy.stats import mannwhitneyu

from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, KFold
from sklearn.utils import resample

warnings.filterwarnings('ignore')

plt.rcParams.update({
    'figure.facecolor': '#0f1117',
    'axes.facecolor': '#1e2335',
    'axes.edgecolor': '#2a3050',
    'axes.labelcolor': '#e2e8f0',
    'xtick.color': '#8892a4',
    'ytick.color': '#8892a4',
    'text.color': '#e2e8f0',
    'grid.color': '#2a3050',
    'grid.alpha': 0.4,
    'figure.dpi': 120,
    'font.size': 11,
    'legend.fontsize': 9,
})

print("✅ Librerías cargadas")

PALETTE = {
    ('SL', 10): '#4f8ef7',
    ('SL', 30): '#a78bfa',
    ('SL', 50): '#22d3ee',
    ('ST', 10): '#10b981',
    ('ST', 30): '#f59e0b',
    ('ST', 50): '#ef4444',
}

CONFIG = {
    'DRIVE_PATH': './Data/',
    'SCRATCH_LENGTH': 250.0,
    'LAT_THRESH': 2.0,
    'BIN_SIZE_UM': 2.5,          # 2.5 µm → ~100 ventanas
    'MIN_PTS_PER_BIN': 10,       # Solo 10 puntos mínimo
    'SG_WINDOW': 11,
    'SG_POLYORDER': 3,
    'CONTAMINATION': 0.10,
    'RF_PARAMS': {
        'n_estimators': 100,
        'max_depth': 5,
        'min_samples_leaf': 1,
        'random_state': 42,
        'n_jobs': -1
    },
    'OUTPUT_PATH': './TiAlV_ScratchTest/resultados_ML_3hojas.xlsx',
    'PLOT_PATH': './TiAlV_ScratchTest/graficos/'
}

COLS = ['nd', 'nf', 'ld', 'lf', 'fric', 'time']

print("✅ Configuración cargada")

def find_excel_files_3hojas(base_path):
    folders = ['SL_10', 'SL_30', 'SL_50', 'ST_10', 'ST_30', 'ST_50']
    all_files = []
    for folder in folders:
        folder_path = os.path.join(base_path, folder)
        print(f"🔍 Buscando en carpeta: {os.path.exists(folder_path)} {folder_path}")
        if os.path.exists(folder_path):
            xlsx_files = glob.glob(os.path.join(folder_path, '*.xlsx'))
            for f in xlsx_files:
                filename = os.path.basename(f)
                rep = 1
                rep_match = re.search(r'rep[_\s]?(\d+)|_(\d+)_|(\d+)[.]xlsx', filename.lower())
                if rep_match:
                    rep = int(rep_match.group(1) or rep_match.group(2) or rep_match.group(3) or 1)
                all_files.append({
                    'path': f,
                    'condition': folder,
                    'section': folder.split('_')[0],
                    'load': int(folder.split('_')[1]),
                    'filename': filename,
                    'folder': folder,
                    'rep': rep
                })
    return all_files


def load_3hojas_file(path):
    try:
        xl = pd.ExcelFile(path)
        sheet_names = xl.sheet_names
        data = {}
        for sheet_name in sheet_names:
            sheet_lower = sheet_name.lower()
            if 'full' in sheet_lower or 'complete' in sheet_lower or 'original' in sheet_lower:
                data['full'] = pd.read_excel(path, sheet_name=sheet_name)
            elif 'caracterizacion' in sheet_lower or 'scratch' in sheet_lower or 'rayado' in sheet_lower:
                data['caracterizacion'] = pd.read_excel(path, sheet_name=sheet_name)
            elif 'lateral' in sheet_lower or 'friccion' in sheet_lower or 'vs' in sheet_lower:
                data['lateral_vs_friccion'] = pd.read_excel(path, sheet_name=sheet_name)
        if len(data) < 3:
            for i, sheet_name in enumerate(sheet_names[:3]):
                if i == 0:
                    data['full'] = pd.read_excel(path, sheet_name=sheet_name)
                elif i == 1:
                    data['caracterizacion'] = pd.read_excel(path, sheet_name=sheet_name)
                elif i == 2:
                    data['lateral_vs_friccion'] = pd.read_excel(path, sheet_name=sheet_name)
        for key in data:
            df = data[key]
            if df.shape[1] >= 6:
                df = df.iloc[:, :6]
            if df.shape[1] == 6:
                df.columns = COLS
            for col in df.columns:
                if col in COLS:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
            df = df.dropna().reset_index(drop=True)
            data[key] = df
        return data
    except Exception as e:
        raise ValueError(f"Error al cargar {path}: {e}")


def cargar_todos_los_datos_3hojas(base_path):
    print("\n" + "=" * 60)
    print("📂 CARGANDO DATOS (3 HOJAS)")
    print("=" * 60)
    file_list = find_excel_files_3hojas(base_path)
    print(f"\n🔍 Archivos encontrados: {len(file_list)}")
    if len(file_list) == 0:
        print("❌ No se encontraron archivos. Verifica la ruta.")
        return []
    datasets = []
    for i, meta in enumerate(file_list, 1):
        try:
            data_dict = load_3hojas_file(meta['path'])
            datasets.append({
                'section': meta['section'],
                'load_mN': meta['load'],
                'rep': meta['rep'],
                'condition_id': f"{meta['section']}_{meta['load']}mN",
                'filename': meta['filename'],
                'folder': meta['folder'],
                'path': meta['path'],
                'data': data_dict
            })
            print(f"✅ [{i:2d}/{len(file_list)}] {datasets[-1]['condition_id']:12s} "
                  f"rep{datasets[-1]['rep']}  |  {meta['filename']}")
        except Exception as e:
            print(f"❌ [{i:2d}/{len(file_list)}] Error: {meta['filename']} → {str(e)[:50]}")
    print(f"\n✅ Total cargados: {len(datasets)} archivos")
    return datasets


def separate_three_parts(df, scratch_length=250.0, lat_thresh=5.0):
    df = df.copy().reset_index(drop=True)
    idx_scratch_start = df[df['ld'] > lat_thresh].index
    if len(idx_scratch_start) == 0:
        raise ValueError('No se detectó inicio del scratch')
    scratch_start = idx_scratch_start[0]
    idx_scratch_end = df[df['ld'] > scratch_length * 0.95].index
    if len(idx_scratch_end) == 0:
        raise ValueError('No se detectó fin del scratch')
    scratch_end = idx_scratch_end[0]
    post_start = scratch_end
    for i in range(scratch_end, min(scratch_end + 3000, len(df))):
        if df.iloc[i]['ld'] < scratch_length * 0.90:
            post_start = i
            break
    post_end = len(df)
    for i in range(post_start, len(df)):
        if df.iloc[i]['ld'] < lat_thresh:
            post_end = i
            break
    df_pre = df.iloc[:scratch_start].copy().reset_index(drop=True)
    df_scratch = df.iloc[scratch_start:scratch_end].copy().reset_index(drop=True)
    df_post = df.iloc[post_start:post_end].copy().reset_index(drop=True)
    return df_pre, df_scratch, df_post


def aplicar_separacion_3hojas(datasets):
    print("\n" + "=" * 60)
    print("✂️ SEPARACIÓN EN 3 PARTES (desde hoja FULL)")
    print("=" * 60)
    print(f"\n{'Condición':15s} {'Pre (pts)':>10} {'Scratch (pts)':>15} {'Post (pts)':>12}")
    print('─' * 55)
    processed = []
    for d in datasets:
        try:
            df_full = d['data'].get('full')
            if df_full is None:
                print(f"{d['condition_id']:15s} ❌ No hay hoja 'Full'")
                continue
            pre, scratch, post = separate_three_parts(
                df_full, CONFIG['SCRATCH_LENGTH'], CONFIG['LAT_THRESH']
            )
            d['pre'] = pre
            d['scratch'] = scratch
            d['post'] = post
            d['caracterizacion'] = d['data'].get('caracterizacion')
            d['lateral_vs_friccion'] = d['data'].get('lateral_vs_friccion')
            processed.append(d)
            print(f"{d['condition_id']:15s} {len(pre):>10,} {len(scratch):>15,} {len(post):>12,}")
        except Exception as e:
            print(f"{d['condition_id']:15s} ❌ Error: {e}")
    print(f"\n✅ Separación completada: {len(processed)} archivos")
    return processed


def apply_sg_filter(df, window=11, polyorder=3):
    df = df.copy()
    if len(df) >= window:
        try:
            df['nd_f'] = savgol_filter(df['nd'], window, polyorder)
            df['fric_f'] = savgol_filter(df['fric'], window, polyorder)
        except:
            df['nd_f'] = df['nd']
            df['fric_f'] = df['fric']
    else:
        df['nd_f'] = df['nd']
        df['fric_f'] = df['fric']
    return df


def aplicar_filtro_todos(datasets):
    print("\n" + "=" * 60)
    print("🧹 FILTRO SAVITZKY-GOLAY")
    print("=" * 60)
    for d in datasets:
        d['pre'] = apply_sg_filter(d['pre'])
        d['scratch'] = apply_sg_filter(d['scratch'])
        d['post'] = apply_sg_filter(d['post'])
    print(f"✅ Filtro aplicado a {len(datasets)} archivos")
    return datasets


def window_stats(df_part, bins, prefix, cols=['nd_f', 'fric_f', 'lf', 'nf']):
    rows = []
    for i in range(len(bins) - 1):
        lo, hi = bins[i], bins[i+1]
        seg = df_part[(df_part['ld'] >= lo) & (df_part['ld'] < hi)]
        if len(seg) < CONFIG['MIN_PTS_PER_BIN']:
            continue
        row = {'pos_center': round((lo + hi) / 2, 3)}
        for col in cols:
            if col in seg.columns and len(seg[col]) > 0:
                row[f'{prefix}_{col}_mean'] = seg[col].mean()
                row[f'{prefix}_{col}_std'] = seg[col].std()
                row[f'{prefix}_{col}_min'] = seg[col].min()
                row[f'{prefix}_{col}_max'] = seg[col].max()
        rows.append(row)
    return pd.DataFrame(rows)


FEATURE_COLS = [
    'pre_nd_mean', 'pre_nd_std', 'pre_fric_mean',
    'sc_nd_mean', 'sc_nd_std', 'sc_nd_range',
    'sc_fric_mean', 'sc_fric_std', 'sc_fric_min', 'sc_fric_max',
    'sc_lf_mean', 'sc_lf_std', 'sc_nf_mean',
    'delta_pre_sc', 'delta_sc_post', 'desgaste_neto',
    'energy_proxy', 'elastic_recovery', 'scratch_roughness',
    'section_num', 'load_mN',
]

TARGET_COF = 'po_fric_mean'
TARGET_ND = 'po_nd_mean'


def build_features_3hojas(d):
    bins = np.arange(0, CONFIG['SCRATCH_LENGTH'] + CONFIG['BIN_SIZE_UM'], CONFIG['BIN_SIZE_UM'])
    feat_pre = window_stats(d['pre'], bins, 'pre', ['nd_f', 'fric_f'])
    feat_sc = window_stats(d['scratch'], bins, 'sc', ['nd_f', 'fric_f', 'lf', 'nf'])
    feat_po = window_stats(d['post'], bins, 'po', ['nd_f', 'fric_f'])
    
    if len(feat_pre) == 0 or len(feat_sc) == 0 or len(feat_po) == 0:
        return None
    
    # 🔽 CORRECCIÓN: Usar outer join para conservar todas las posiciones
    feat = (feat_pre
            .merge(feat_sc, on='pos_center', how='outer')
            .merge(feat_po, on='pos_center', how='outer'))
    
    if len(feat) == 0:
        return None
    
    # Rellenar valores faltantes con interpolación
    feat = feat.sort_values('pos_center').reset_index(drop=True)
    feat = feat.interpolate(method='linear', limit_direction='both')
    
    # Renombrar columnas
    feat = feat.rename(columns={
        'pre_nd_f_mean': 'pre_nd_mean', 'pre_nd_f_std': 'pre_nd_std',
        'pre_fric_f_mean': 'pre_fric_mean',
        'sc_nd_f_mean': 'sc_nd_mean', 'sc_nd_f_std': 'sc_nd_std',
        'sc_nd_f_min': 'sc_nd_min', 'sc_nd_f_max': 'sc_nd_max',
        'sc_fric_f_mean': 'sc_fric_mean', 'sc_fric_f_std': 'sc_fric_std',
        'sc_fric_f_min': 'sc_fric_min', 'sc_fric_f_max': 'sc_fric_max',
        'sc_lf_mean': 'sc_lf_mean', 'sc_lf_std': 'sc_lf_std',
        'sc_nf_mean': 'sc_nf_mean',
        'po_nd_f_mean': 'po_nd_mean', 'po_fric_f_mean': 'po_fric_mean',
    })
    
    # Calcular features derivados
    feat['sc_nd_range'] = feat['sc_nd_max'] - feat['sc_nd_min']
    feat['delta_pre_sc'] = feat['sc_nd_mean'] - feat['pre_nd_mean']
    feat['delta_sc_post'] = feat['po_nd_mean'] - feat['sc_nd_mean']
    feat['desgaste_neto'] = feat['po_nd_mean'] - feat['pre_nd_mean']
    feat['energy_proxy'] = feat['sc_nf_mean'] * abs(feat['sc_nd_mean'])
    feat['elastic_recovery'] = feat['delta_sc_post'] / (abs(feat['sc_nd_mean']) + 1e-6)
    feat['scratch_roughness'] = feat['sc_nd_std'] / (abs(feat['sc_nd_mean']) + 1e-6)
    feat['section'] = d['section']
    feat['section_num'] = 1 if d['section'] == 'SL' else 0
    feat['load_mN'] = d['load_mN']
    feat['rep'] = d['rep']
    feat['condition_id'] = d['condition_id']
    
    # Eliminar filas con NaN en columnas importantes
    feat = feat.dropna(subset=FEATURE_COLS + [TARGET_COF, TARGET_ND])
    
    return feat


def diagnosticar_puntos_por_ventana(datasets):
    print("\n" + "=" * 60)
    print("🔍 DIAGNÓSTICO DE PUNTOS POR VENTANA")
    print("=" * 60)
    
    for d in datasets:
        sc = d['scratch']
        print(f"\n📊 {d['condition_id']}:")
        print(f"  Total puntos en scratch: {len(sc):,}")
        
        bin_size = CONFIG['BIN_SIZE_UM']
        pts_por_ventana = []
        for start in np.arange(0, 250, bin_size):
            end = start + bin_size
            pts = len(sc[(sc['ld'] >= start) & (sc['ld'] < end)])
            pts_por_ventana.append(pts)
        
        pts_no_cero = [p for p in pts_por_ventana if p > 0]
        if pts_no_cero:
            print(f"\n  📈 Estadísticas de puntos por ventana:")
            print(f"    Min: {min(pts_no_cero)} puntos")
            print(f"    Max: {max(pts_no_cero)} puntos")
            print(f"    Media: {np.mean(pts_no_cero):.1f} puntos")
            print(f"    Ventanas con datos: {len(pts_no_cero)} / {len(pts_por_ventana)}")


def construir_dataset_features(datasets):
    print("\n" + "=" * 60)
    print("🛠️ CONSTRUYENDO FEATURES")
    print("=" * 60)
    all_feat = []
    for d in datasets:
        try:
            f = build_features_3hojas(d)
            if f is not None and len(f) > 0:
                all_feat.append(f)
                print(f"✅ {d['condition_id']:12s} → {len(f):3d} ventanas")
            else:
                print(f"⚠️ {d['condition_id']:12s} → ventanas insuficientes")
        except Exception as e:
            print(f"❌ {d['condition_id']:12s} → Error: {e}")
    if not all_feat:
        print("❌ No se generaron features")
        return None
    df_all = pd.concat(all_feat, ignore_index=True)
    df_all = df_all.dropna(subset=FEATURE_COLS + [TARGET_COF, TARGET_ND])
    print(f"\n📊 Dataset final: {len(df_all)} ventanas × {len(FEATURE_COLS)} features")
    print(f"\nVentanas por condición:")
    print(df_all.groupby('condition_id').size().to_string())
    return df_all

'''
def entrenar_modelos_con_aumento(df_all):
    print("\n" + "=" * 60)
    print("🎯 ENTRENANDO MODELOS - CON AUMENTACIÓN DE DATOS")
    print("=" * 60)
    
    if df_all is None or len(df_all) < 3:
        print("❌ Datos insuficientes para entrenar")
        return df_all, pd.DataFrame(), pd.DataFrame()
    
    n_samples = len(df_all)
    n_conditions = len(df_all['condition_id'].unique())
    
    print(f"📊 Dataset original: {n_samples} muestras, {n_conditions} condiciones")
    
    augmented_dfs = [df_all]
    # Generar copias con ruido
    n_copies = max(5, 20 // (n_samples // n_conditions + 1))
    print(f"🔄 Generando {n_copies} copias con ruido...")
    
    for i in range(n_copies):
        df_noise = df_all.copy()
        noise_cols = [c for c in FEATURE_COLS if c not in ['section_num', 'load_mN']]
        for col in noise_cols:
            noise = np.random.normal(0, 0.05 * df_noise[col].std(), len(df_noise))
            df_noise[col] = df_noise[col] + noise
        augmented_dfs.append(df_noise)
    
    df_aug = pd.concat(augmented_dfs, ignore_index=True)
    print(f"📊 Dataset aumentado: {len(df_aug)} muestras")
    
    X = df_aug[FEATURE_COLS].values
    y_cof = df_aug[TARGET_COF].values
    y_nd = df_aug[TARGET_ND].values
    
    from sklearn.model_selection import StratifiedKFold
    condition_groups = df_aug['condition_id'].values
    
    n_splits = min(5, len(df_aug) // 2)
    if n_splits < 2:
        n_splits = 2
    
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    scores_cof = []
    scores_nd = []
    rmse_cof = []
    rmse_nd = []
    
    for train_idx, test_idx in skf.split(X, condition_groups):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train_cof, y_test_cof = y_cof[train_idx], y_cof[test_idx]
        y_train_nd, y_test_nd = y_nd[train_idx], y_nd[test_idx]
        
        sc = StandardScaler()
        X_train_sc = sc.fit_transform(X_train)
        X_test_sc = sc.transform(X_test)
        
        rf_cof = RandomForestRegressor(**CONFIG['RF_PARAMS'])
        rf_nd = RandomForestRegressor(**CONFIG['RF_PARAMS'])
        rf_cof.fit(X_train_sc, y_train_cof)
        rf_nd.fit(X_train_sc, y_train_nd)
        
        y_pred_cof = rf_cof.predict(X_test_sc)
        y_pred_nd = rf_nd.predict(X_test_sc)
        
        scores_cof.append(r2_score(y_test_cof, y_pred_cof))
        scores_nd.append(r2_score(y_test_nd, y_pred_nd))
        rmse_cof.append(np.sqrt(mean_squared_error(y_test_cof, y_pred_cof)))
        rmse_nd.append(np.sqrt(mean_squared_error(y_test_nd, y_pred_nd)))
    
    sc_final = StandardScaler()
    X_aug_scaled = sc_final.fit_transform(X)
    
    rf_cof_final = RandomForestRegressor(**CONFIG['RF_PARAMS'])
    rf_nd_final = RandomForestRegressor(**CONFIG['RF_PARAMS'])
    rf_cof_final.fit(X_aug_scaled, y_cof)
    rf_nd_final.fit(X_aug_scaled, y_nd)
    
    X_orig = df_all[FEATURE_COLS].values
    X_orig_scaled = sc_final.transform(X_orig)
    pred_cof_all = rf_cof_final.predict(X_orig_scaled)
    pred_nd_all = rf_nd_final.predict(X_orig_scaled)
    
    df_all = df_all.copy()
    df_all['pred_cof'] = pred_cof_all
    df_all['pred_nd'] = pred_nd_all
    
    mean_r2_cof = np.mean(scores_cof) if scores_cof else 0
    std_r2_cof = np.std(scores_cof) if scores_cof else 0
    mean_r2_nd = np.mean(scores_nd) if scores_nd else 0
    std_r2_nd = np.std(scores_nd) if scores_nd else 0
    
    df_res_cof = pd.DataFrame({
        'condition': df_all['condition_id'].unique(),
        'R2': [mean_r2_cof] * n_conditions,
        'RMSE': [np.mean(rmse_cof) if rmse_cof else 1.0] * n_conditions
    })
    
    df_res_nd = pd.DataFrame({
        'condition': df_all['condition_id'].unique(),
        'R2': [mean_r2_nd] * n_conditions,
        'RMSE': [np.mean(rmse_nd) if rmse_nd else 1.0] * n_conditions
    })
    
    print(f'\n📊 Resultados (con aumentación):')
    print(f'COF → R² = {mean_r2_cof:.4f} ± {std_r2_cof:.4f}')
    print(f'ND  → R² = {mean_r2_nd:.4f} ± {std_r2_nd:.4f}')
    if rmse_cof:
        print(f'COF → RMSE = {np.mean(rmse_cof):.4f}')
    if rmse_nd:
        print(f'ND  → RMSE = {np.mean(rmse_nd):.2f} nm')
    
    return df_all, df_res_cof, df_res_nd

 # Después del entrenamiento en app3.py:
import pickle
os.makedirs('./TiAlV_ScratchTest/modelos_entrenados/', exist_ok=True)
with open('./TiAlV_ScratchTest/modelos_entrenados/model_cof.pkl', 'wb') as f:
    pickle.dump(rf_cof_final, f)
    with open('./TiAlV_ScratchTest/modelos_entrenados/model_nd.pkl', 'wb') as f:
        pickle.dump(rf_nd_final, f)
    with open('./TiAlV_ScratchTest/modelos_entrenados/scaler.pkl', 'wb') as f:
       pickle.dump(sc_final, f)
'''
def entrenar_modelos_con_aumento(df_all):
    print("\n" + "=" * 60)
    print("🎯 ENTRENANDO MODELOS - CON AUMENTACIÓN DE DATOS")
    print("=" * 60)
    
    if df_all is None or len(df_all) < 3:
        print("❌ Datos insuficientes para entrenar")
        return df_all, pd.DataFrame(), pd.DataFrame()
    
    n_samples = len(df_all)
    n_conditions = len(df_all['condition_id'].unique())
    
    print(f"📊 Dataset original: {n_samples} muestras, {n_conditions} condiciones")
    
    augmented_dfs = [df_all]
    n_copies = max(5, 20 // (n_samples // n_conditions + 1))
    print(f"🔄 Generando {n_copies} copias con ruido...")
    
    for i in range(n_copies):
        df_noise = df_all.copy()
        noise_cols = [c for c in FEATURE_COLS if c not in ['section_num', 'load_mN']]
        for col in noise_cols:
            noise = np.random.normal(0, 0.05 * df_noise[col].std(), len(df_noise))
            df_noise[col] = df_noise[col] + noise
        augmented_dfs.append(df_noise)
    
    df_aug = pd.concat(augmented_dfs, ignore_index=True)
    print(f"📊 Dataset aumentado: {len(df_aug)} muestras")
    
    X = df_aug[FEATURE_COLS].values
    y_cof = df_aug[TARGET_COF].values
    y_nd = df_aug[TARGET_ND].values
    
    from sklearn.model_selection import StratifiedKFold
    condition_groups = df_aug['condition_id'].values
    
    n_splits = min(5, len(df_aug) // 2)
    if n_splits < 2:
        n_splits = 2
    
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    scores_cof = []
    scores_nd = []
    rmse_cof = []
    rmse_nd = []
    
    for train_idx, test_idx in skf.split(X, condition_groups):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train_cof, y_test_cof = y_cof[train_idx], y_cof[test_idx]
        y_train_nd, y_test_nd = y_nd[train_idx], y_nd[test_idx]
        
        sc = StandardScaler()
        X_train_sc = sc.fit_transform(X_train)
        X_test_sc = sc.transform(X_test)
        
        rf_cof = RandomForestRegressor(**CONFIG['RF_PARAMS'])
        rf_nd = RandomForestRegressor(**CONFIG['RF_PARAMS'])
        rf_cof.fit(X_train_sc, y_train_cof)
        rf_nd.fit(X_train_sc, y_train_nd)
        
        y_pred_cof = rf_cof.predict(X_test_sc)
        y_pred_nd = rf_nd.predict(X_test_sc)
        
        scores_cof.append(r2_score(y_test_cof, y_pred_cof))
        scores_nd.append(r2_score(y_test_nd, y_pred_nd))
        rmse_cof.append(np.sqrt(mean_squared_error(y_test_cof, y_pred_cof)))
        rmse_nd.append(np.sqrt(mean_squared_error(y_test_nd, y_pred_nd)))
    
    sc_final = StandardScaler()
    X_aug_scaled = sc_final.fit_transform(X)
    
    rf_cof_final = RandomForestRegressor(**CONFIG['RF_PARAMS'])
    rf_nd_final = RandomForestRegressor(**CONFIG['RF_PARAMS'])
    rf_cof_final.fit(X_aug_scaled, y_cof)
    rf_nd_final.fit(X_aug_scaled, y_nd)
    
    # 🔽 NUEVO: GUARDAR MODELOS
    import pickle
    model_dir = './TiAlV_ScratchTest/modelos_entrenados/'
    os.makedirs(model_dir, exist_ok=True)
    
    try:
        with open(os.path.join(model_dir, 'model_cof.pkl'), 'wb') as f:
            pickle.dump(rf_cof_final, f)
        with open(os.path.join(model_dir, 'model_nd.pkl'), 'wb') as f:
            pickle.dump(rf_nd_final, f)
        with open(os.path.join(model_dir, 'scaler.pkl'), 'wb') as f:
            pickle.dump(sc_final, f)
        with open(os.path.join(model_dir, 'feature_cols.pkl'), 'wb') as f:
            pickle.dump(FEATURE_COLS, f)
        print(f"✅ Modelos guardados en: {model_dir}")
    except Exception as e:
        print(f"⚠️ Error al guardar modelos: {e}")
    
    X_orig = df_all[FEATURE_COLS].values
    X_orig_scaled = sc_final.transform(X_orig)
    pred_cof_all = rf_cof_final.predict(X_orig_scaled)
    pred_nd_all = rf_nd_final.predict(X_orig_scaled)
    
    df_all = df_all.copy()
    df_all['pred_cof'] = pred_cof_all
    df_all['pred_nd'] = pred_nd_all
    
    mean_r2_cof = np.mean(scores_cof) if scores_cof else 0
    std_r2_cof = np.std(scores_cof) if scores_cof else 0
    mean_r2_nd = np.mean(scores_nd) if scores_nd else 0
    std_r2_nd = np.std(scores_nd) if scores_nd else 0
    
    df_res_cof = pd.DataFrame({
        'condition': df_all['condition_id'].unique(),
        'R2': [mean_r2_cof] * n_conditions,
        'RMSE': [np.mean(rmse_cof) if rmse_cof else 1.0] * n_conditions
    })
    
    df_res_nd = pd.DataFrame({
        'condition': df_all['condition_id'].unique(),
        'R2': [mean_r2_nd] * n_conditions,
        'RMSE': [np.mean(rmse_nd) if rmse_nd else 1.0] * n_conditions
    })
    
    print(f'\n📊 Resultados (con aumentación):')
    print(f'COF → R² = {mean_r2_cof:.4f} ± {std_r2_cof:.4f}')
    print(f'ND  → R² = {mean_r2_nd:.4f} ± {std_r2_nd:.4f}')
    if rmse_cof:
        print(f'COF → RMSE = {np.mean(rmse_cof):.4f}')
    if rmse_nd:
        print(f'ND  → RMSE = {np.mean(rmse_nd):.2f} nm')
    
    return df_all, df_res_cof, df_res_nd

"""
GUARDAR MODELOS DESDE RESULTADOS EXISTENTES
Ejecuta esto después de app3.py para guardar los modelos
"""

import pickle
import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

def guardar_modelos_desde_resultados():
    """Guarda los modelos usando los resultados del último entrenamiento"""
    
    print("=" * 60)
    print("💾 GUARDANDO MODELOS DESDE RESULTADOS")
    print("=" * 60)
    
    # Crear directorio
    model_dir = './TiAlV_ScratchTest/modelos_entrenados/'
    os.makedirs(model_dir, exist_ok=True)
    
    # Cargar el dataset completo
    try:
        df_all = pd.read_excel('./TiAlV_ScratchTest/resultados_ML_3hojas.xlsx', 
                               sheet_name='Dataset_completo')
        print(f"✅ Dataset cargado: {len(df_all)} muestras")
    except:
        print("❌ No se pudo cargar el dataset")
        return False
    
    # Features y targets
    FEATURE_COLS = [
        'pre_nd_mean', 'pre_nd_std', 'pre_fric_mean',
        'sc_nd_mean', 'sc_nd_std', 'sc_nd_range',
        'sc_fric_mean', 'sc_fric_std', 'sc_fric_min', 'sc_fric_max',
        'sc_lf_mean', 'sc_lf_std', 'sc_nf_mean',
        'delta_pre_sc', 'delta_sc_post', 'desgaste_neto',
        'energy_proxy', 'elastic_recovery', 'scratch_roughness',
        'section_num', 'load_mN',
    ]
    
    TARGET_COF = 'po_fric_mean'
    TARGET_ND = 'po_nd_mean'
    
    # Preparar datos
    X = df_all[FEATURE_COLS].values
    y_cof = df_all[TARGET_COF].values
    y_nd = df_all[TARGET_ND].values
    
    # Escalar
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Entrenar modelos (con parámetros optimizados)
    print("🔄 Entrenando modelos finales...")
    
    rf_cof = RandomForestRegressor(
        n_estimators=100,
        max_depth=5,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1
    )
    rf_cof.fit(X_scaled, y_cof)
    
    rf_nd = RandomForestRegressor(
        n_estimators=100,
        max_depth=5,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1
    )
    rf_nd.fit(X_scaled, y_nd)
    
    # Guardar modelos
    try:
        with open(os.path.join(model_dir, 'model_cof.pkl'), 'wb') as f:
            pickle.dump(rf_cof, f)
        print("✅ model_cof.pkl guardado")
        
        with open(os.path.join(model_dir, 'model_nd.pkl'), 'wb') as f:
            pickle.dump(rf_nd, f)
        print("✅ model_nd.pkl guardado")
        
        with open(os.path.join(model_dir, 'scaler.pkl'), 'wb') as f:
            pickle.dump(scaler, f)
        print("✅ scaler.pkl guardado")
        
        with open(os.path.join(model_dir, 'feature_cols.pkl'), 'wb') as f:
            pickle.dump(FEATURE_COLS, f)
        print("✅ feature_cols.pkl guardado")
        
        print(f"\n✅ Todos los modelos guardados en: {model_dir}")
        return True
        
    except Exception as e:
        print(f"❌ Error al guardar: {e}")
        return False



def visualizar_separacion(datasets):
    if not datasets:
        return
    sample = datasets[0]
    fig, axes = plt.subplots(3, 2, figsize=(16, 10))
    fig.suptitle(f"Separación automática — {sample['condition_id']}", fontsize=13)
    _plot_name = '01_separacion_automatica'
    partes = [
        (sample['pre'], 'PARTE 1: Pre-perfilometría\n(superficie virgen)', '#4f8ef7'),
        (sample['scratch'], 'PARTE 2: Riscamento\n(el rayado)', '#ef4444'),
        (sample['post'], 'PARTE 3: Post-perfilometría\n(huella residual)', '#10b981'),
    ]
    for row, (df_part, title, color) in enumerate(partes):
        axes[row][0].plot(df_part['ld'], df_part['nd'], color=color, lw=0.8, alpha=0.8)
        axes[row][0].set_title(f'{title} — Profundidad (nm)', fontsize=9)
        axes[row][0].set_ylabel('Despl. Normal (nm)')
        axes[row][0].set_xlabel('Posición lateral (µm)')
        axes[row][0].grid(True, alpha=0.3)
        axes[row][1].plot(df_part['ld'], df_part['fric'], color=color, lw=0.8, alpha=0.8)
        axes[row][1].set_title(f'{title} — COF', fontsize=9)
        axes[row][1].set_ylabel('Friction (COF)')
        axes[row][1].set_xlabel('Posición lateral (µm)')
        axes[row][1].grid(True, alpha=0.3)
        axes[row][0].text(0.02, 0.95,
            f'n={len(df_part):,}  mean={df_part["nd"].mean():.1f}nm',
            transform=axes[row][0].transAxes, fontsize=8,
            color='white', va='top',
            bbox=dict(boxstyle='round', facecolor='#2a3050', alpha=0.7))
    plt.tight_layout()
    _plot_dir = CONFIG.get('PLOT_PATH', './TiAlV_ScratchTest/graficos/')
    os.makedirs(_plot_dir, exist_ok=True)
    _plot_path = os.path.join(_plot_dir, f'{_plot_name}.png')
    plt.savefig(_plot_path, dpi=150, bbox_inches='tight', facecolor='#0f1117')
    plt.close()
    print(f'📥 Gráfico guardado: {_plot_path}')


def visualizar_filter_effect(datasets):
    if not datasets:
        return
    sample = datasets[0]
    sc = sample['scratch']
    fig, axes = plt.subplots(1, 2, figsize=(16, 4))
    fig.suptitle(f"Efecto del filtro — {sample['condition_id']} (Parte 2: Riscamento)")
    _plot_name = '02_efecto_filtro'
    axes[0].plot(sc['ld'], sc['nd'], color='#ef444466', lw=0.8, label='Original')
    axes[0].plot(sc['ld'], sc['nd_f'], color='#10b981', lw=1.5, label='Filtrada')
    axes[0].set_ylabel('Profundidad (nm)')
    axes[0].set_xlabel('Posición (µm)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(sc['ld'], sc['fric'], color='#ef444466', lw=0.8, label='Original')
    axes[1].plot(sc['ld'], sc['fric_f'], color='#10b981', lw=1.5, label='Filtrada')
    axes[1].set_ylabel('COF')
    axes[1].set_xlabel('Posición (µm)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    _plot_dir = CONFIG.get('PLOT_PATH', './TiAlV_ScratchTest/graficos/')
    os.makedirs(_plot_dir, exist_ok=True)
    _plot_path = os.path.join(_plot_dir, f'{_plot_name}.png')
    plt.savefig(_plot_path, dpi=150, bbox_inches='tight', facecolor='#0f1117')
    plt.close()
    print(f'📥 Gráfico guardado: {_plot_path}')


def visualizar_features_lineadas(df_all):
    if df_all is None or len(df_all) == 0:
        return
    conditions = df_all['condition_id'].unique()
    if len(conditions) == 0:
        return
    
    # Mostrar todas las condiciones en una sola figura
    n_cond = len(conditions)
    fig, axes = plt.subplots(n_cond, 2, figsize=(16, 4 * n_cond))
    if n_cond == 1:
        axes = [axes]
    fig.suptitle("Las 3 partes alineadas por posición — Todas las condiciones", fontsize=13)
    _plot_name = '03_partes_alineadas'
    
    for idx, cond in enumerate(conditions):
        grp = df_all[df_all['condition_id'] == cond]
        if len(grp) == 0:
            continue
        color = PALETTE.get((cond.split('_')[0], int(cond.split('_')[1].replace('mN', ''))), '#888')
        
        axes[idx][0].plot(grp['pos_center'], grp['pre_nd_mean'],
                         color='#4f8ef7', lw=2, label='Pre', alpha=0.9)
        axes[idx][0].plot(grp['pos_center'], grp['sc_nd_mean'],
                         color='#ef4444', lw=2, label='Scratch', alpha=0.9)
        axes[idx][0].plot(grp['pos_center'], grp['po_nd_mean'],
                         color='#10b981', lw=2.5, label='Post (TARGET)', alpha=0.9)
        axes[idx][0].fill_between(grp['pos_center'], grp['pre_nd_mean'], grp['po_nd_mean'],
                                  color='#10b981', alpha=0.08)
        axes[idx][0].set_title(f'{cond} — Profundidad (nm)', fontsize=9)
        axes[idx][0].set_ylabel('Profundidad (nm)')
        axes[idx][0].legend(fontsize=8)
        axes[idx][0].grid(True, alpha=0.3)
        
        axes[idx][1].plot(grp['pos_center'], grp['pre_fric_mean'],
                         color='#4f8ef7', lw=2, label='Pre', alpha=0.9)
        axes[idx][1].plot(grp['pos_center'], grp['sc_fric_mean'],
                         color='#ef4444', lw=2, label='Scratch', alpha=0.9)
        axes[idx][1].plot(grp['pos_center'], grp['po_fric_mean'],
                         color='#10b981', lw=2.5, label='Post (TARGET)', alpha=0.9)
        axes[idx][1].set_title(f'{cond} — COF', fontsize=9)
        axes[idx][1].set_ylabel('COF')
        axes[idx][1].set_xlabel('Posición lateral (µm)')
        axes[idx][1].legend(fontsize=8)
        axes[idx][1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    _plot_dir = CONFIG.get('PLOT_PATH', './TiAlV_ScratchTest/graficos/')
    os.makedirs(_plot_dir, exist_ok=True)
    _plot_path = os.path.join(_plot_dir, f'{_plot_name}.png')
    plt.savefig(_plot_path, dpi=150, bbox_inches='tight', facecolor='#0f1117')
    plt.close()
    print(f'📥 Gráfico guardado: {_plot_path}')


def visualizar_resultados_modelos(df_all, df_res_cof, df_res_nd):
    if df_all is None or len(df_all) == 0:
        return
    if len(df_res_cof) == 0 or len(df_res_nd) == 0:
        print("⚠️ No hay resultados de modelos para graficar")
        return
        
    conditions = sorted(df_all['condition_id'].unique())
    
    # --- Gráfico 1: R² por condición ---
    _plot_name = '04_r2_por_condicion'
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('R² por condición (con aumentación)', fontsize=13)
    
    df_res_cof_valid = df_res_cof[df_res_cof['condition'].isin(conditions)]
    df_res_nd_valid = df_res_nd[df_res_nd['condition'].isin(conditions)]
    
    if len(df_res_cof_valid) == 0 or len(df_res_nd_valid) == 0:
        print("⚠️ No hay datos válidos para graficar R²")
        plt.close()
        return
    
    bar_colors = [PALETTE.get((c.split('_')[0], int(c.split('_')[1].replace('mN', ''))), '#888')
                  for c in df_res_cof_valid['condition']]
    
    for ax, df_res, title in [
        (axes[0], df_res_cof_valid, 'COF residual'),
        (axes[1], df_res_nd_valid, 'Profundidad residual (nm)'),
    ]:
        if len(df_res) == 0:
            ax.text(0.5, 0.5, 'Sin datos', ha='center', va='center')
            continue
        bars = ax.bar(df_res['condition'], df_res['R2'],
                      color=bar_colors[:len(df_res)], edgecolor='#2a3050', linewidth=0.5)
        ax.axhline(df_res['R2'].mean(), color='white', linestyle='--',
                   linewidth=1.2, alpha=0.6, label=f'Media = {df_res["R2"].mean():.3f}')
        ax.set_ylim(-0.2, 1.05)
        ax.set_ylabel('R²')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        ax.tick_params(axis='x', rotation=30)
        for bar, val in zip(bars, df_res['R2']):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.02, f'{val:.3f}',
                    ha='center', va='bottom', fontsize=9)
    plt.tight_layout()
    _plot_dir = CONFIG.get('PLOT_PATH', './TiAlV_ScratchTest/graficos/')
    os.makedirs(_plot_dir, exist_ok=True)
    _plot_path = os.path.join(_plot_dir, f'{_plot_name}.png')
    plt.savefig(_plot_path, dpi=150, bbox_inches='tight', facecolor='#0f1117')
    plt.close()
    print(f'📥 Gráfico guardado: {_plot_path}')

    # --- Gráfico 2: Predicciones a lo largo de la pista ---
    _plot_name = '05_predicciones_pista'
    n_conditions = len(conditions)
    if n_conditions == 0:
        return
        
    fig, axes = plt.subplots(n_conditions, 2, figsize=(16, 3.5 * n_conditions))
    if n_conditions == 1:
        axes = [axes]
    fig.suptitle('Predicción vs Real a lo largo de la pista (250 µm)', fontsize=13)
    
    for ax_row, cond in zip(axes, conditions):
        grp = df_all[df_all['condition_id'] == cond].dropna(subset=['pred_cof', 'pred_nd'])
        if len(grp) == 0:
            for ax in ax_row:
                ax.text(0.5, 0.5, f'Sin datos para {cond}', ha='center', va='center')
            continue
            
        color = PALETTE.get((cond.split('_')[0],
                             int(cond.split('_')[1].replace('mN', ''))), '#888')
        for ax, y_col, p_col, ylabel in [
            (ax_row[0], TARGET_COF, 'pred_cof', 'COF'),
            (ax_row[1], TARGET_ND, 'pred_nd', 'Profundidad (nm)'),
        ]:
            ax.plot(grp['pos_center'], grp[y_col], color=color, lw=2, label='Real', alpha=0.9)
            ax.plot(grp['pos_center'], grp[p_col], color='white', lw=1.5, label='Predicho',
                    linestyle='--', alpha=0.7)
            ax.set_title(f'{cond} — {ylabel}', fontsize=10)
            ax.set_ylabel(ylabel)
            ax.set_xlabel('Posición (µm)')
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _plot_path = os.path.join(_plot_dir, f'{_plot_name}.png')
    plt.savefig(_plot_path, dpi=150, bbox_inches='tight', facecolor='#0f1117')
    plt.close()
    print(f'📥 Gráfico guardado: {_plot_path}')


def visualizar_feature_importance(df_all):
    if df_all is None or len(df_all) == 0:
        return
    _plot_name = '06_feature_importance'
    sc_global = StandardScaler()
    X_global = sc_global.fit_transform(df_all[FEATURE_COLS].values)
    
    if len(X_global) < 3:
        print("⚠️ Datos insuficientes para feature importance")
        return None, None
        
    rf_cof_g = RandomForestRegressor(**CONFIG['RF_PARAMS']).fit(X_global, df_all[TARGET_COF].values)
    rf_nd_g = RandomForestRegressor(**CONFIG['RF_PARAMS']).fit(X_global, df_all[TARGET_ND].values)
    imp_cof = pd.Series(rf_cof_g.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
    imp_nd = pd.Series(rf_nd_g.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle('Importancia de features — modelo global', fontsize=13)
    imp_cof.head(12).plot(kind='barh', ax=axes[0], color='#4f8ef7aa', edgecolor='#4f8ef7')
    axes[0].set_title('→ COF residual')
    axes[0].invert_yaxis()
    axes[0].grid(True, alpha=0.3, axis='x')
    axes[0].set_xlabel('Importancia (Gini)')
    imp_nd.head(12).plot(kind='barh', ax=axes[1], color='#10b981aa', edgecolor='#10b981')
    axes[1].set_title('→ Profundidad residual (nm)')
    axes[1].invert_yaxis()
    axes[1].grid(True, alpha=0.3, axis='x')
    axes[1].set_xlabel('Importancia (Gini)')
    plt.tight_layout()
    _plot_dir = CONFIG.get('PLOT_PATH', './TiAlV_ScratchTest/graficos/')
    os.makedirs(_plot_dir, exist_ok=True)
    _plot_path = os.path.join(_plot_dir, f'{_plot_name}.png')
    plt.savefig(_plot_path, dpi=150, bbox_inches='tight', facecolor='#0f1117')
    plt.close()
    print(f'📥 Gráfico guardado: {_plot_path}')
    print('\n🔍 Interpretación física:')
    top_cof = imp_cof.index[0]
    top_nd = imp_nd.index[0]
    interp = {
        'load_mN': '→ Los regímenes 10/30/50 mN son muy distintos',
        'section_num': '→ Anisotropía SL≠ST detectada',
        'desgaste_neto': '→ La diferencia pre-post predice mejor el daño',
        'delta_pre_sc': '→ La penetración relativa domina la predicción',
        'elastic_recovery': '→ Estructura Widmanstätten controla la recuperación',
        'energy_proxy': '→ La energía disipada predice el desgaste',
    }
    print(f'  Top feature COF:         {top_cof:25s} {interp.get(top_cof, "")}')
    print(f'  Top feature Profundidad: {top_nd:25s} {interp.get(top_nd, "")}')
    return rf_cof_g, rf_nd_g


def detectar_anomalias(df_all):
    print("\n" + "=" * 60)
    print("⚠️ DETECCIÓN DE ANOMALÍAS")
    print("=" * 60)
    _plot_name = '07_anomalias'
    ANOM_FEAT = [
        'sc_nd_mean', 'sc_nd_std', 'sc_nd_range',
        'sc_fric_mean', 'sc_fric_std',
        'desgaste_neto', 'delta_pre_sc',
        'energy_proxy', 'elastic_recovery',
    ]
    
    if len(df_all) < 5:
        print(f"⚠️ Dataset muy pequeño ({len(df_all)} muestras) para detección de anomalías")
        df_all = df_all.copy()
        df_all['anomaly'] = 1
        df_all['anomaly_score'] = 0
        return df_all
    
    X_anom = StandardScaler().fit_transform(df_all[ANOM_FEAT].values)
    iso = IsolationForest(
        n_estimators=200, contamination=CONFIG['CONTAMINATION'],
        random_state=42, n_jobs=-1
    )
    df_all = df_all.copy()
    df_all['anomaly'] = iso.fit_predict(X_anom)
    df_all['anomaly_score'] = iso.score_samples(X_anom)
    n_anom = (df_all['anomaly'] == -1).sum()
    print(f'Anomalías detectadas: {n_anom} / {len(df_all)} ({100 * n_anom / len(df_all):.1f}%)')
    
    conditions = sorted(df_all['condition_id'].unique())
    if len(conditions) == 0:
        return df_all
        
    fig, axes = plt.subplots(len(conditions), 1, figsize=(16, 3 * len(conditions)))
    if len(conditions) == 1:
        axes = [axes]
    fig.suptitle('Mapa de anomalías — posibles poros y variaciones microestructurales', fontsize=13)
    
    for ax, cond in zip(axes, conditions):
        grp = df_all[df_all['condition_id'] == cond]
        normal = grp[grp['anomaly'] == 1]
        anom = grp[grp['anomaly'] == -1]
        color = PALETTE.get((cond.split('_')[0],
                             int(cond.split('_')[1].replace('mN', ''))), '#888')
        if len(normal) > 0:
            ax.plot(normal['pos_center'], normal['desgaste_neto'],
                    color=color, lw=1.5, alpha=0.9, label='Normal')
        if len(anom) > 0:
            ax.scatter(anom['pos_center'], anom['desgaste_neto'],
                       color='#ef4444', s=80, zorder=5, marker='^',
                       label=f'Anomalía (n={len(anom)})',
                       edgecolors='white', linewidths=0.5)
        ax.set_title(f'{cond} — Desgaste neto (nm)', fontsize=10)
        ax.set_ylabel('Desgaste neto (nm)')
        ax.set_xlabel('Posición lateral (µm)')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _plot_dir = CONFIG.get('PLOT_PATH', './TiAlV_ScratchTest/graficos/')
    os.makedirs(_plot_dir, exist_ok=True)
    _plot_path = os.path.join(_plot_dir, f'{_plot_name}.png')
    plt.savefig(_plot_path, dpi=150, bbox_inches='tight', facecolor='#0f1117')
    plt.close()
    print(f'📥 Gráfico guardado: {_plot_path}')
    print('\nPosiciones anómalas por condición:')
    for cond in conditions:
        pos = df_all[(df_all['condition_id'] == cond) &
                     (df_all['anomaly'] == -1)]['pos_center'].values
        if len(pos) > 0:
            print(f'  {cond}: {np.round(pos, 1)} µm')
    return df_all


def visualizar_anisotropia(df_all):
    if df_all is None or len(df_all) == 0:
        return
    _plot_name = '08_anisotropia'
    loads = sorted(df_all['load_mN'].unique())
    if len(loads) == 0:
        return
        
    fig, axes = plt.subplots(2, len(loads), figsize=(6 * len(loads), 8))
    if len(loads) == 1:
        axes = [[axes[0]], [axes[1]]]
    fig.suptitle('Anisotropía SL vs ST — Ti6Al4V EB-PBF', fontsize=13)
    
    for col, load in enumerate(loads):
        for row, (target, ylabel) in enumerate([
            ('desgaste_neto', 'Desgaste neto (nm)'),
            (TARGET_COF, 'COF residual'),
        ]):
            ax = axes[row][col]
            for sec, ls in [('SL', '-'), ('ST', '--')]:
                grp = df_all[(df_all['section'] == sec) & (df_all['load_mN'] == load)]
                if len(grp) == 0:
                    continue
                color = PALETTE.get((sec, load), '#888')
                ax.plot(grp['pos_center'], grp[target],
                        color=color, lw=2, ls=ls, label=sec, alpha=0.9)
            ax.set_title(f'{load} mN', fontsize=10)
            ax.set_xlabel('Posición (µm)')
            ax.set_ylabel(ylabel, fontsize=9)
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _plot_dir = CONFIG.get('PLOT_PATH', './TiAlV_ScratchTest/graficos/')
    os.makedirs(_plot_dir, exist_ok=True)
    _plot_path = os.path.join(_plot_dir, f'{_plot_name}.png')
    plt.savefig(_plot_path, dpi=150, bbox_inches='tight', facecolor='#0f1117')
    plt.close()
    print(f'📥 Gráfico guardado: {_plot_path}')
    print('\n🔬 Test de anisotropía SL vs ST (Mann-Whitney U):')
    print(f'{"Carga":>8} {"p-valor":>12} {"Conclusión"}')
    print('─' * 45)
    for load in loads:
        sl = df_all[(df_all['section'] == 'SL') & (df_all['load_mN'] == load)]['desgaste_neto'].values
        st = df_all[(df_all['section'] == 'ST') & (df_all['load_mN'] == load)]['desgaste_neto'].values
        if len(sl) > 0 and len(st) > 0:
            _, p = mannwhitneyu(sl, st, alternative='two-sided')
            sig = '✅ Anisotropía significativa' if p < 0.05 else '❌ Sin diferencia significativa'
            print(f'{load:>6} mN   {p:>12.4f}   {sig}')


def exportar_resultados(df_all, df_res_cof, df_res_nd, rf_cof_g, rf_nd_g, datasets):
    print("\n" + "=" * 60)
    print("💾 EXPORTANDO RESULTADOS")
    print("=" * 60)
    OUTPUT = CONFIG['OUTPUT_PATH']
    try:
        os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
        with pd.ExcelWriter(OUTPUT, engine='openpyxl') as writer:
            df_all.to_excel(writer, sheet_name='Dataset_completo', index=False)
            print("✅ Dataset_completo")
            
            if len(df_res_cof) > 0 and len(df_res_nd) > 0:
                metrics_df = pd.DataFrame({
                    'Condición': df_res_cof['condition'].values if 'condition' in df_res_cof else [],
                    'R2_COF': df_res_cof['R2'].round(4) if 'R2' in df_res_cof else [],
                    'RMSE_COF': df_res_cof['RMSE'].round(5) if 'RMSE' in df_res_cof else [],
                    'R2_Profundidad': df_res_nd['R2'].round(4) if 'R2' in df_res_nd else [],
                    'RMSE_Profundidad_nm': df_res_nd['RMSE'].round(2) if 'RMSE' in df_res_nd else [],
                })
                if len(metrics_df) > 0:
                    metrics_df.to_excel(writer, sheet_name='Metricas_LOCO', index=False)
                    print("✅ Metricas_LOCO")
            
            if 'anomaly' in df_all.columns:
                anom_df = df_all[df_all['anomaly'] == -1][[
                    'condition_id', 'pos_center', 'anomaly_score',
                    'sc_nd_mean', 'sc_fric_mean', 'desgaste_neto', 'energy_proxy'
                ]]
                if len(anom_df) > 0:
                    anom_df.to_excel(writer, sheet_name='Anomalias', index=False)
                    print("✅ Anomalias")
            
            if rf_cof_g is not None and rf_nd_g is not None:
                imp_df = pd.DataFrame({
                    'Feature': FEATURE_COLS,
                    'Imp_COF': rf_cof_g.feature_importances_,
                    'Imp_ND': rf_nd_g.feature_importances_,
                }).sort_values('Imp_COF', ascending=False)
                imp_df.to_excel(writer, sheet_name='Feature_importance', index=False)
                print("✅ Feature_importance")
            
            summary_cols = ['desgaste_neto', TARGET_COF, TARGET_ND, 'sc_fric_mean', 'sc_nd_mean', 'energy_proxy']
            summary_cols = [c for c in summary_cols if c in df_all.columns]
            if len(summary_cols) > 0:
                df_all.groupby('condition_id')[summary_cols].agg(['mean', 'std']).round(4).to_excel(
                    writer, sheet_name='Resumen_condiciones')
                print("✅ Resumen_condiciones")
            
            info_hojas = []
            for d in datasets:
                info_hojas.append({
                    'Condición': d['condition_id'],
                    'Rep': d['rep'],
                    'Archivo': d['filename'],
                    'Full_pts': len(d['data'].get('full', pd.DataFrame())),
                    'Pre_pts': len(d.get('pre', pd.DataFrame())),
                    'Scratch_pts': len(d.get('scratch', pd.DataFrame())),
                    'Post_pts': len(d.get('post', pd.DataFrame())),
                })
            pd.DataFrame(info_hojas).to_excel(writer, sheet_name='Info_archivos', index=False)
            print("✅ Info_archivos")
        print(f"\n✅ Exportado: {OUTPUT}")
    except Exception as e:
        print(f"❌ Error al exportar: {e}")
        df_all.to_csv('resultados_backup.csv', index=False)
        print("✅ Backup guardado como 'resultados_backup.csv'")


def ejecutar_pipeline_3hojas():
    print("=" * 60)
    print("🚀 PIPELINE ML COMPLETO - CORREGIDO")
    print("=" * 60)
    print(f"📅 Fecha: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"📊 Configuración: BIN_SIZE={CONFIG['BIN_SIZE_UM']}µm, MIN_PTS={CONFIG['MIN_PTS_PER_BIN']}")
    
    datasets = cargar_todos_los_datos_3hojas(CONFIG['DRIVE_PATH'])
    if not datasets:
        print("❌ No se encontraron datos.")
        return None
    
    datasets = aplicar_separacion_3hojas(datasets)
    if not datasets:
        print("❌ Error en la separación.")
        return None
    
    visualizar_separacion(datasets)
    datasets = aplicar_filtro_todos(datasets)
    visualizar_filter_effect(datasets)
    
    diagnosticar_puntos_por_ventana(datasets)
    
    df_all = construir_dataset_features(datasets)
    if df_all is None or len(df_all) == 0:
        print("❌ No se pudieron construir features.")
        return None
    
    visualizar_features_lineadas(df_all)
    
    df_all, df_res_cof, df_res_nd = entrenar_modelos_con_aumento(df_all)
    
    if len(df_res_cof) == 0 or len(df_res_nd) == 0:
        print("⚠️ No se pudieron entrenar modelos correctamente")
        df_res_cof = pd.DataFrame({
            'condition': df_all['condition_id'].unique(),
            'R2': [0.0] * len(df_all['condition_id'].unique()),
            'RMSE': [1.0] * len(df_all['condition_id'].unique())
        })
        df_res_nd = pd.DataFrame({
            'condition': df_all['condition_id'].unique(),
            'R2': [0.0] * len(df_all['condition_id'].unique()),
            'RMSE': [1.0] * len(df_all['condition_id'].unique())
        })
    
    visualizar_resultados_modelos(df_all, df_res_cof, df_res_nd)
    rf_cof_g, rf_nd_g = visualizar_feature_importance(df_all)
    df_all = detectar_anomalias(df_all)
    visualizar_anisotropia(df_all)
    exportar_resultados(df_all, df_res_cof, df_res_nd, rf_cof_g, rf_nd_g, datasets)
    
    print("\n" + "=" * 60)
    print("📊 RESUMEN FINAL")
    print("=" * 60)
    n_anom = (df_all['anomaly'] == -1).sum() if 'anomaly' in df_all.columns else 0
    
    if len(df_res_cof) > 0 and 'R2' in df_res_cof:
        mean_r2_cof = df_res_cof["R2"].mean()
        std_r2_cof = df_res_cof["R2"].std()
    else:
        mean_r2_cof = 0.0
        std_r2_cof = 0.0
        
    if len(df_res_nd) > 0 and 'R2' in df_res_nd:
        mean_r2_nd = df_res_nd["R2"].mean()
        std_r2_nd = df_res_nd["R2"].std()
    else:
        mean_r2_nd = 0.0
        std_r2_nd = 0.0
    
    print(f"""
    📈 Estadísticas:
    • Archivos procesados:     {len(datasets)}
    • Condiciones evaluadas:   {len(df_all['condition_id'].unique())}
    • Ventanas originales:     {len(df_all)}
    • Anomalías detectadas:    {n_anom}

    📊 Rendimiento (con aumentación):
    • COF → R² = {mean_r2_cof:.4f} ± {std_r2_cof:.4f}
    • Profundidad → R² = {mean_r2_nd:.4f} ± {std_r2_nd:.4f}
    """)
    
    return {
        'df_all': df_all,
        'df_res_cof': df_res_cof,
        'df_res_nd': df_res_nd,
        'rf_cof_g': rf_cof_g,
        'rf_nd_g': rf_nd_g,
        'datasets': datasets
    }

# Después de entrenar los modelos (en app3.py, después de la línea ~850)
# Agregar al final de la función ejecutar_pipeline_3hojas():

def guardar_modelos(rf_cof_final, rf_nd_final, sc_final):
    """Guarda los modelos entrenados para uso posterior"""
    import pickle
    
    model_dir = './TiAlV_ScratchTest/modelos_entrenados/'
    os.makedirs(model_dir, exist_ok=True)
    
    try:
        with open(os.path.join(model_dir, 'model_cof.pkl'), 'wb') as f:
            pickle.dump(rf_cof_final, f)
        with open(os.path.join(model_dir, 'model_nd.pkl'), 'wb') as f:
            pickle.dump(rf_nd_final, f)
        with open(os.path.join(model_dir, 'scaler.pkl'), 'wb') as f:
            pickle.dump(sc_final, f)
        print("✅ Modelos guardados en:", model_dir)
        return True
    except Exception as e:
        print(f"❌ Error al guardar modelos: {e}")
        return False

if __name__ == "__main__":
    CONFIG['DRIVE_PATH'] = './Data/'
    resultados = ejecutar_pipeline_3hojas()
    guardar_modelos_desde_resultados()
    if resultados is not None:
        print("\n" + "=" * 60)
        print("✅ PIPELINE COMPLETADO EXITOSAMENTE")
        print("=" * 60)
        print(f"\n📁 Resultados guardados en: {CONFIG['OUTPUT_PATH']}")
    else:
        print("\n❌ El pipeline no se completó correctamente.")