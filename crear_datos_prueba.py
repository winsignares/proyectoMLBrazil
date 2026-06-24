"""
CREADOR DE DATOS DE PRUEBA PARA SCRATCH TEST
Genera un archivo Excel con formato realista para probar el modelo
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime

# ============================================
# CONFIGURACIÓN
# ============================================
OUTPUT_DIR = './Data/Prueba/'
FILENAME = 'SL_15mN_horizontal_250um.xlsx'  # Ejemplo: 15 mN (nueva carga)

# Parámetros físicos realistas
SCRATCH_LENGTH_UM = 250.0
NUM_POINTS = 35000  # Total de puntos

# ============================================
# FUNCIONES PARA GENERAR DATOS REALISTAS
# ============================================

def generar_perfil_pre(posiciones):
    """Genera perfil de pre-perfilometría (superficie virgen)"""
    # Superficie plana con rugosidad (~50 nm)
    rugosidad = np.random.normal(0, 15, len(posiciones))
    # Pequeña inclinación
    inclinacion = posiciones * 0.01
    # Algunas irregularidades localizadas
    irregularidades = 0
    for centro in [50, 150, 200]:
        irregularidades += 15 * np.exp(-(posiciones - centro)**2 / 100)
    
    return rugosidad + inclinacion + irregularidades

def generar_perfil_scratch(posiciones):
    """Genera perfil de scratch (durante el rayado)"""
    # Profundidad variable a lo largo del scratch
    # Inicio: ~50 nm, aumenta hasta ~300 nm, luego se estabiliza
    profundidad_base = -50 - 200 * (1 - np.exp(-posiciones / 80))
    
    # Ruido y rugosidad del scratch
    ruido = np.random.normal(0, 8, len(posiciones))
    
    # Oscilaciones debido al material
    oscilaciones = 15 * np.sin(posiciones * 0.05) + 10 * np.sin(posiciones * 0.12)
    
    # Picos debido a poros o inclusiones
    picos = np.zeros(len(posiciones))
    for centro in [30, 80, 140, 210]:
        picos += 25 * np.exp(-(posiciones - centro)**2 / 15)
    
    # Pile-up (material acumulado en los bordes)
    pile_up = 20 * np.sin(posiciones / 20) * 0.3
    
    return profundidad_base + ruido + oscilaciones + picos + pile_up

def generar_perfil_post(posiciones):
    """Genera perfil de post-perfilometría (daño residual)"""
    # Recuperación elástica (~20-30% de recuperación)
    profundidad_base = -30 - 150 * (1 - np.exp(-posiciones / 80))
    
    # Rugosidad post-scratch
    ruido = np.random.normal(0, 10, len(posiciones))
    
    # Plástico (deformación permanente)
    plastico = -15 * np.sin(posiciones / 10) * 0.2
    
    # Algunas grietas o defectos
    defectos = np.zeros(len(posiciones))
    for centro in [45, 120, 190, 230]:
        defectos += 20 * np.exp(-(posiciones - centro)**2 / 5)
    
    return profundidad_base + ruido + plastico + defectos

def generar_cof(posiciones, carga):
    """Genera coeficiente de fricción realista"""
    # COF base depende de la carga
    if carga == 10:
        cof_base = 0.25
    elif carga == 30:
        cof_base = 0.30
    else:  # 50 mN
        cof_base = 0.35
    
    # Variación a lo largo del scratch
    variacion = 0.1 * np.sin(posiciones * 0.02) + 0.05 * np.cos(posiciones * 0.05)
    
    # Ruido
    ruido = np.random.normal(0, 0.02, len(posiciones))
    
    # Picos por adherencia
    picos = np.zeros(len(posiciones))
    for centro in [60, 130, 200]:
        picos += 0.03 * np.exp(-(posiciones - centro)**2 / 20)
    
    return cof_base + variacion + ruido + picos

def generar_force_normal(carga_mN):
    """Genera fuerza normal en mN"""
    # Fuerza normal con pequeñas variaciones
    base = carga_mN * 1000  # Convertir a mN
    variacion = np.random.normal(0, base * 0.02, NUM_POINTS)
    return base + variacion

# ============================================
# GENERACIÓN DEL DATASET COMPLETO
# ============================================

def crear_archivo_prueba(section='SL', carga=15, output_dir=OUTPUT_DIR):
    """Crea un archivo de prueba con datos realistas"""
    
    print("=" * 60)
    print("📊 CREANDO DATOS DE PRUEBA")
    print("=" * 60)
    print(f"Condición: {section}_{carga}mN")
    
    # Crear directorio
    os.makedirs(output_dir, exist_ok=True)
    
    # Posiciones a lo largo del scratch (µm)
    posiciones = np.linspace(0, SCRATCH_LENGTH_UM, NUM_POINTS)
    
    # Generar datos
    print("🔄 Generando perfiles...")
    nd_pre = generar_perfil_pre(posiciones)
    nd_scratch = generar_perfil_scratch(posiciones)
    nd_post = generar_perfil_post(posiciones)
    
    # Fuerza normal (nf)
    nf = generar_force_normal(carga)
    
    # Fuerza lateral (lf) - relacionada con COF
    cof = generar_cof(posiciones, carga)
    lf = cof * nf / 1000  # Convertir a N
    
    # Longitud lateral (ld) = posición
    ld = posiciones
    
    # Fricción = COF
    fric = cof
    
    # Tiempo (simulado)
    time = np.linspace(0, 30, NUM_POINTS)  # 30 segundos
    
    # Crear DataFrames para cada hoja
    print("📝 Creando hojas del Excel...")
    
    # Hoja 1: Full (todos los datos combinados)
    df_full = pd.DataFrame({
        'nd': np.concatenate([nd_pre, nd_scratch, nd_post]),
        'nf': np.concatenate([nf, nf, nf])[:len(nd_pre) + len(nd_scratch) + len(nd_post)],
        'ld': np.concatenate([posiciones, posiciones + SCRATCH_LENGTH_UM, posiciones + 2*SCRATCH_LENGTH_UM])[:len(nd_pre) + len(nd_scratch) + len(nd_post)],
        'lf': np.concatenate([lf, lf, lf])[:len(nd_pre) + len(nd_scratch) + len(nd_post)],
        'fric': np.concatenate([fric, fric, fric])[:len(nd_pre) + len(nd_scratch) + len(nd_post)],
        'time': np.concatenate([time, time + 30, time + 60])[:len(nd_pre) + len(nd_scratch) + len(nd_post)]
    })
    
    # Hoja 2: Caracterizacion (solo scratch)
    df_scratch = pd.DataFrame({
        'nd': nd_scratch,
        'nf': nf,
        'ld': posiciones,
        'lf': lf,
        'fric': fric,
        'time': time
    })
    
    # Hoja 3: Lateral_vs_Friccion (relación LF vs Fricción)
    df_lateral = pd.DataFrame({
        'lf': lf,
        'fric': fric,
        'ld': posiciones
    })
    
    # Guardar a Excel
    filepath = os.path.join(output_dir, f'{section}_{carga}mN_horizontal_250um.xlsx')
    
    with pd.ExcelWriter(filepath, engine='openpyxl') as writer:
        df_full.to_excel(writer, sheet_name='Full', index=False)
        df_scratch.to_excel(writer, sheet_name='Caracterizacion', index=False)
        df_lateral.to_excel(writer, sheet_name='Lateral_vs_Friccion', index=False)
    
    print(f"✅ Archivo creado: {filepath}")
    print(f"📊 Tamaño: {len(df_full)} filas")
    print(f"📋 Hojas: Full, Caracterizacion, Lateral_vs_Friccion")
    
    # Mostrar estadísticas
    print("\n📈 Estadísticas de los datos generados:")
    print(f"  Profundidad scratch: {nd_scratch.min():.1f} a {nd_scratch.max():.1f} nm")
    print(f"  COF promedio: {fric.mean():.3f} ± {fric.std():.3f}")
    print(f"  Fuerza normal: {nf.mean():.0f} ± {nf.std():.0f} µN")
    print(f"  Carga: {carga} mN")
    
    return filepath

def crear_varios_archivos_prueba():
    """Crea varios archivos de prueba para diferentes condiciones"""
    print("\n" + "=" * 60)
    print("📦 CREANDO MÚLTIPLES ARCHIVOS DE PRUEBA")
    print("=" * 60)
    
    condiciones = [
        ('SL', 10),
        ('SL', 15),  # Nueva condición intermedia
        ('SL', 30),
        ('ST', 10),
        ('ST', 15),  # Nueva condición intermedia
        ('ST', 30),
    ]
    
    archivos_creados = []
    for section, carga in condiciones:
        try:
            filepath = crear_archivo_prueba(section, carga)
            archivos_creados.append(filepath)
        except Exception as e:
            print(f"❌ Error creando {section}_{carga}mN: {e}")
    
    print(f"\n✅ Creados {len(archivos_creados)} archivos de prueba:")
    for f in archivos_creados:
        print(f"  • {f}")
    
    return archivos_creados

# ============================================
# FUNCIÓN PARA VISUALIZAR LOS DATOS
# ============================================

def visualizar_datos_prueba(filepath):
    """Visualiza los datos generados para verificar su calidad"""
    import matplotlib.pyplot as plt
    
    print(f"\n📊 Visualizando: {filepath}")
    
    # Cargar datos
    xl = pd.ExcelFile(filepath)
    df_full = pd.read_excel(filepath, sheet_name='Full')
    df_scratch = pd.read_excel(filepath, sheet_name='Caracterizacion')
    
    # Crear figura
    fig, axes = plt.subplots(3, 2, figsize=(14, 10))
    fig.suptitle(f'Datos de prueba - {os.path.basename(filepath)}', fontsize=14)
    
    # 1. Perfil de profundidad (Full)
    axes[0,0].plot(df_full['ld'], df_full['nd'], 'b-', alpha=0.5, lw=0.5)
    axes[0,0].set_xlabel('Posición lateral (µm)')
    axes[0,0].set_ylabel('Profundidad (nm)')
    axes[0,0].set_title('Perfil completo')
    axes[0,0].grid(True, alpha=0.3)
    
    # 2. COF (Scratch)
    axes[0,1].plot(df_scratch['ld'], df_scratch['fric'], 'r-', alpha=0.5, lw=0.5)
    axes[0,1].set_xlabel('Posición lateral (µm)')
    axes[0,1].set_ylabel('COF')
    axes[0,1].set_title('COF durante el scratch')
    axes[0,1].grid(True, alpha=0.3)
    
    # 3. Profundidad del scratch
    axes[1,0].plot(df_scratch['ld'], df_scratch['nd'], 'g-', alpha=0.5, lw=0.5)
    axes[1,0].set_xlabel('Posición lateral (µm)')
    axes[1,0].set_ylabel('Profundidad (nm)')
    axes[1,0].set_title('Perfil del scratch')
    axes[1,0].grid(True, alpha=0.3)
    
    # 4. Fuerza lateral vs Fricción
    df_lateral = pd.read_excel(filepath, sheet_name='Lateral_vs_Friccion')
    axes[1,1].scatter(df_lateral['lf'], df_lateral['fric'], alpha=0.3, s=1)
    axes[1,1].set_xlabel('Fuerza lateral (N)')
    axes[1,1].set_ylabel('COF')
    axes[1,1].set_title('LF vs COF')
    axes[1,1].grid(True, alpha=0.3)
    
    # 5. Histograma de profundidad
    axes[2,0].hist(df_scratch['nd'], bins=50, color='purple', alpha=0.7)
    axes[2,0].set_xlabel('Profundidad (nm)')
    axes[2,0].set_ylabel('Frecuencia')
    axes[2,0].set_title('Distribución de profundidades')
    axes[2,0].grid(True, alpha=0.3)
    
    # 6. Histograma de COF
    axes[2,1].hist(df_scratch['fric'], bins=50, color='orange', alpha=0.7)
    axes[2,1].set_xlabel('COF')
    axes[2,1].set_ylabel('Frecuencia')
    axes[2,1].set_title('Distribución de COF')
    axes[2,1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Guardar
    plot_path = filepath.replace('.xlsx', '_visualizacion.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight', facecolor='#0f1117')
    plt.close()
    print(f"✅ Gráfico guardado: {plot_path}")

# ============================================
# EJECUCIÓN PRINCIPAL
# ============================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("🔧 GENERADOR DE DATOS DE PRUEBA")
    print("=" * 60)
    
    # Crear archivo de prueba simple
    filepath = crear_archivo_prueba(section='SL', carga=15)
    
    # Visualizar los datos generados
    visualizar_datos_prueba(filepath)
    
    # Opcional: crear múltiples archivos
    # print("\n¿Crear múltiples archivos de prueba? (s/n)")
    # respuesta = input().lower()
    # if respuesta == 's':
    #     crear_varios_archivos_prueba()
    
    print("\n" + "=" * 60)
    print("✅ DATOS DE PRUEBA CREADOS")
    print("=" * 60)
    print(f"\n📁 Archivo: {filepath}")
    print("\n📋 Ahora puedes probar el modelo con:")
    print(f"py test_model.py {filepath}")