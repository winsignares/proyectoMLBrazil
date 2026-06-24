"""
SCRIPT PARA PROBAR EL MODELO ENTRENADO
Uso: py test_model.py [ruta_del_archivo.xlsx]
Ejemplo: py test_model.py ./Data/SL_10/nuevo_archivo.xlsx
"""

import pandas as pd
import numpy as np
import pickle
import os
import sys
import re  # 🔽 IMPORTANTE: Agregar esta línea
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from scipy.signal import savgol_filter

# ============================================
# CONFIGURACIÓN
# ============================================
RESULTS_FILE = './TiAlV_ScratchTest/resultados_ML_3hojas.xlsx'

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

CONFIG = {
    'SCRATCH_LENGTH': 250.0,
    'LAT_THRESH': 2.0,
    'BIN_SIZE_UM': 2.5,
    'MIN_PTS_PER_BIN': 10,
    'SG_WINDOW': 11,
    'SG_POLYORDER': 3,
}

COLS = ['nd', 'nf', 'ld', 'lf', 'fric', 'time']

# ============================================
# FUNCIONES DE CARGA Y PREPROCESAMIENTO
# ============================================

def cargar_o_entrenar_modelos():
    """Carga modelos guardados o entrena desde resultados"""
    
    model_dir = './TiAlV_ScratchTest/modelos_entrenados/'
    
    # Intentar cargar modelos guardados
    try:
        with open(os.path.join(model_dir, 'model_cof.pkl'), 'rb') as f:
            model_cof = pickle.load(f)
        with open(os.path.join(model_dir, 'model_nd.pkl'), 'rb') as f:
            model_nd = pickle.load(f)
        with open(os.path.join(model_dir, 'scaler.pkl'), 'rb') as f:
            scaler = pickle.load(f)
        print("✅ Modelos cargados desde archivos")
        return model_cof, model_nd, scaler
    except:
        print("⚠️ No se encontraron modelos guardados. Entrenando desde resultados...")
    
    # Entrenar desde resultados
    try:
        df = pd.read_excel(RESULTS_FILE, sheet_name='Dataset_completo')
        print(f"✅ Dataset cargado: {len(df)} muestras")
        
        X = df[FEATURE_COLS].values
        y_cof = df[TARGET_COF].values
        y_nd = df[TARGET_ND].values
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        model_cof = RandomForestRegressor(
            n_estimators=100, max_depth=5, 
            min_samples_leaf=1, random_state=42, n_jobs=-1
        )
        model_cof.fit(X_scaled, y_cof)
        
        model_nd = RandomForestRegressor(
            n_estimators=100, max_depth=5,
            min_samples_leaf=1, random_state=42, n_jobs=-1
        )
        model_nd.fit(X_scaled, y_nd)
        
        print("✅ Modelos entrenados desde resultados")
        return model_cof, model_nd, scaler
        
    except Exception as e:
        print(f"❌ Error al entrenar: {e}")
        return None, None, None


def load_and_preprocess(file_path):
    """Carga y preprocesa un archivo Excel para predicción"""
    print(f"📂 Cargando archivo: {file_path}")
    
    xl = pd.ExcelFile(file_path)
    sheet_names = xl.sheet_names
    
    full_sheet = None
    for sheet in sheet_names:
        if 'full' in sheet.lower() or 'complete' in sheet.lower():
            full_sheet = sheet
            break
    
    if full_sheet is None:
        full_sheet = sheet_names[0]
    
    df = pd.read_excel(file_path, sheet_name=full_sheet)
    
    if df.shape[1] >= 6:
        df = df.iloc[:, :6]
        df.columns = COLS
    
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    df = df.dropna().reset_index(drop=True)
    print(f"✅ Datos cargados: {len(df)} puntos")
    return df


def separate_parts(df):
    """Separa las 3 partes del scratch"""
    df = df.copy()
    lat_thresh = CONFIG['LAT_THRESH']
    scratch_length = CONFIG['SCRATCH_LENGTH']
    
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
    
    pre = df.iloc[:scratch_start].copy()
    scratch = df.iloc[scratch_start:scratch_end].copy()
    post = df.iloc[post_start:post_end].copy()
    
    print(f"✅ Partes separadas: Pre={len(pre)}, Scratch={len(scratch)}, Post={len(post)}")
    return pre, scratch, post


def apply_filter(df_part):
    """Aplica filtro Savitzky-Golay"""
    df = df_part.copy()
    window = CONFIG['SG_WINDOW']
    polyorder = CONFIG['SG_POLYORDER']
    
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


def window_stats(df_part, bins, prefix, cols=['nd_f', 'fric_f', 'lf', 'nf']):
    """Calcula estadísticas por ventana"""
    rows = []
    min_pts = CONFIG['MIN_PTS_PER_BIN']
    
    for i in range(len(bins) - 1):
        lo, hi = bins[i], bins[i+1]
        seg = df_part[(df_part['ld'] >= lo) & (df_part['ld'] < hi)]
        if len(seg) < min_pts:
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


def build_features(pre, scratch, post, section='SL', load_mN=10):
    """Construye features a partir de las 3 partes"""
    bins = np.arange(0, CONFIG['SCRATCH_LENGTH'] + CONFIG['BIN_SIZE_UM'], CONFIG['BIN_SIZE_UM'])
    
    feat_pre = window_stats(pre, bins, 'pre', ['nd_f', 'fric_f'])
    feat_sc = window_stats(scratch, bins, 'sc', ['nd_f', 'fric_f', 'lf', 'nf'])
    feat_po = window_stats(post, bins, 'po', ['nd_f', 'fric_f'])
    
    if len(feat_pre) == 0 or len(feat_sc) == 0 or len(feat_po) == 0:
        return None
    
    feat = (feat_pre
            .merge(feat_sc, on='pos_center', how='outer')
            .merge(feat_po, on='pos_center', how='outer'))
    
    if len(feat) == 0:
        return None
    
    feat = feat.sort_values('pos_center').reset_index(drop=True)
    feat = feat.interpolate(method='linear', limit_direction='both')
    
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
    
    feat['sc_nd_range'] = feat['sc_nd_max'] - feat['sc_nd_min']
    feat['delta_pre_sc'] = feat['sc_nd_mean'] - feat['pre_nd_mean']
    feat['delta_sc_post'] = feat['po_nd_mean'] - feat['sc_nd_mean']
    feat['desgaste_neto'] = feat['po_nd_mean'] - feat['pre_nd_mean']
    feat['energy_proxy'] = feat['sc_nf_mean'] * abs(feat['sc_nd_mean'])
    feat['elastic_recovery'] = feat['delta_sc_post'] / (abs(feat['sc_nd_mean']) + 1e-6)
    feat['scratch_roughness'] = feat['sc_nd_std'] / (abs(feat['sc_nd_mean']) + 1e-6)
    feat['section_num'] = 1 if section == 'SL' else 0
    feat['load_mN'] = load_mN
    
    feat = feat[FEATURE_COLS]
    feat = feat.dropna()
    
    return feat


def predict_from_file(file_path, model_cof, model_nd, scaler):
    """Realiza predicción para un archivo completo"""
    print("\n" + "=" * 60)
    print("🔮 PREDICCIÓN PARA NUEVA MUESTRA")
    print("=" * 60)
    
    # Extraer información del nombre del archivo
    filename = os.path.basename(file_path)
    section = 'SL' if 'SL' in filename else 'ST'
    
    # Buscar carga en mN
    load_match = re.search(r'(\d+)mN', filename)
    load_mN = int(load_match.group(1)) if load_match else 10
    
    print(f"📋 Condición detectada: {section}_{load_mN}mN")
    
    # Cargar y preprocesar
    df = load_and_preprocess(file_path)
    pre, scratch, post = separate_parts(df)
    
    # Aplicar filtro
    pre_f = apply_filter(pre)
    scratch_f = apply_filter(scratch)
    post_f = apply_filter(post)
    
    # Construir features
    features = build_features(pre_f, scratch_f, post_f, section, load_mN)
    
    if features is None or len(features) == 0:
        print("❌ No se pudieron construir features")
        return None
    
    print(f"✅ Features construidos: {len(features)} ventanas")
    
    # Escalar y predecir
    X = features.values
    X_scaled = scaler.transform(X)
    
    pred_cof = model_cof.predict(X_scaled)
    pred_nd = model_nd.predict(X_scaled)
    
    # Crear DataFrame de resultados
    results = features[['pre_nd_mean', 'sc_nd_mean', 'desgaste_neto']].copy()
    results['pos_center'] = np.arange(len(results)) * CONFIG['BIN_SIZE_UM'] + CONFIG['BIN_SIZE_UM']/2
    results['pred_cof'] = pred_cof
    results['pred_nd'] = pred_nd
    
    print(f"\n📊 Resumen de predicciones:")
    print(f"  COF promedio: {pred_cof.mean():.4f} ± {pred_cof.std():.4f}")
    print(f"  Profundidad promedio: {pred_nd.mean():.2f} ± {pred_nd.std():.2f} nm")
    
    return results


def save_prediction_results(results, output_path):
    """Guarda los resultados de la predicción"""
    if results is None:
        return
    
    # Guardar CSV
    csv_path = output_path.replace('.xlsx', '.csv') if '.xlsx' in output_path else output_path + '.csv'
    results.to_csv(csv_path, index=False)
    print(f"✅ Resultados guardados en: {csv_path}")
    
    # Guardar Excel
    excel_path = output_path.replace('.csv', '.xlsx') if '.csv' in output_path else output_path + '.xlsx'
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        results.to_excel(writer, sheet_name='Predicciones', index=False)
        
        stats = pd.DataFrame({
            'Métrica': ['COF_media', 'COF_std', 'COF_min', 'COF_max',
                       'Profundidad_media_nm', 'Profundidad_std_nm', 'Profundidad_min_nm', 'Profundidad_max_nm'],
            'Valor': [
                results['pred_cof'].mean(), results['pred_cof'].std(),
                results['pred_cof'].min(), results['pred_cof'].max(),
                results['pred_nd'].mean(), results['pred_nd'].std(),
                results['pred_nd'].min(), results['pred_nd'].max()
            ]
        })
        stats.to_excel(writer, sheet_name='Estadisticas', index=False)
    
    print(f"✅ Resultados guardados en: {excel_path}")
    
    # Generar gráfico
    plot_predictions(results, excel_path)


def plot_predictions(results, output_path=None):
    """Genera gráficos de las predicciones"""
    import matplotlib.pyplot as plt
    
    if results is None or len(results) == 0:
        return
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    # COF
    axes[0].plot(results['pos_center'], results['pred_cof'], 
                color='#4f8ef7', lw=2, label='COF predicho')
    axes[0].fill_between(results['pos_center'], 
                        results['pred_cof'] - results['pred_cof'].std(),
                        results['pred_cof'] + results['pred_cof'].std(),
                        color='#4f8ef7', alpha=0.2)
    axes[0].set_ylabel('COF')
    axes[0].set_title('Predicción de COF a lo largo de la pista')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    
    # Profundidad
    axes[1].plot(results['pos_center'], results['pred_nd'], 
                color='#10b981', lw=2, label='Profundidad predicha')
    axes[1].plot(results['pos_center'], results['sc_nd_mean'], 
                color='#ef4444', lw=1.5, linestyle='--', alpha=0.7, label='Profundidad real (scratch)')
    axes[1].fill_between(results['pos_center'], 
                        results['pred_nd'] - results['pred_nd'].std(),
                        results['pred_nd'] + results['pred_nd'].std(),
                        color='#10b981', alpha=0.2)
    axes[1].set_ylabel('Profundidad (nm)')
    axes[1].set_xlabel('Posición lateral (µm)')
    axes[1].set_title('Predicción de Profundidad vs Real')
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    
    plt.suptitle('Predicciones del modelo de scratch test', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if output_path:
        plot_path = output_path.replace('.xlsx', '_predicciones.png')
        plt.savefig(plot_path, dpi=150, bbox_inches='tight', facecolor='#0f1117')
        print(f"✅ Gráfico guardado en: {plot_path}")
    
    plt.close()


def main():
    """Función principal"""
    print("=" * 60)
    print("🔮 SISTEMA DE PREDICCIÓN - SCRATCH TEST")
    print("=" * 60)
    
    # Verificar argumentos
    if len(sys.argv) < 2:
        print("\n❌ Error: Debes especificar la ruta del archivo")
        print("\n📝 Uso: py test_model.py [ruta_del_archivo.xlsx]")
        print("📝 Ejemplo: py test_model.py ./Data/Prueba/SL_15mN_horizontal_250um.xlsx")
        sys.exit(1)
    
    file_path = sys.argv[1]
    
    if not os.path.exists(file_path):
        print(f"\n❌ Error: El archivo {file_path} no existe")
        sys.exit(1)
    
    # Cargar o entrenar modelos
    model_cof, model_nd, scaler = cargar_o_entrenar_modelos()
    
    if model_cof is None or model_nd is None or scaler is None:
        print("❌ No se pudieron obtener modelos")
        sys.exit(1)
    
    # Realizar predicción
    results = predict_from_file(file_path, model_cof, model_nd, scaler)
    
    if results is None:
        print("❌ Error en la predicción")
        sys.exit(1)
    
    # Guardar resultados
    output_dir = './TiAlV_ScratchTest/predicciones/'
    os.makedirs(output_dir, exist_ok=True)
    
    base_name = os.path.splitext(os.path.basename(file_path))[0]
    output_path = os.path.join(output_dir, f'{base_name}_predicciones.xlsx')
    
    save_prediction_results(results, output_path)
    
    print("\n" + "=" * 60)
    print("✅ PREDICCIÓN COMPLETADA EXITOSAMENTE")
    print("=" * 60)


if __name__ == "__main__":
    main()