import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import f_oneway
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, auc, classification_report, cohen_kappa_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score, roc_curve
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV 
from config import (
    CLASES, DATA_RAW_DIR, DATA_PROCESSED_DIR, FIGURES_DIR, FS, MODEL_PATH, MODELS_DIR,
    RESULTS_DIR, STEP_SIZE, WINDOW_SIZE
)
from processing import (
    FEATURE_NAMES, COLS_BIOMECANICAS, construir_dataset_completo
)

# =====================================================================
# 1. SELECCIÓN DE CARACTERÍSTICAS
# =====================================================================
def comparar_metodos_seleccion(X_df: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
    clases_unicas = np.unique(y)
    f_scores, p_vals = [], []

    for col in X_df.columns:
        grupos = [X_df.loc[y == c, col].to_numpy() for c in clases_unicas]
        f_stat, p_val = f_oneway(*grupos)
        f_scores.append(f_stat if not np.isnan(f_stat) else 0.0)
        p_vals.append(p_val if not np.isnan(p_val) else 1.0)

    rf_selector = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    rf_selector.fit(X_df, y)

    df_rank = pd.DataFrame({
        "caracteristica": X_df.columns,
        "anova_f_score": np.round(f_scores, 4),
        "anova_p_val": np.round(p_vals, 6),
        "rf_importance": np.round(rf_selector.feature_importances_, 5),
    })
    df_rank["rank_anova"] = df_rank["anova_f_score"].rank(ascending=False).astype(int)
    df_rank["rank_rf"] = df_rank["rf_importance"].rank(ascending=False).astype(int)
    return df_rank.sort_values("rank_anova").reset_index(drop=True)

def seleccionar_caracteristicas(X_df: pd.DataFrame, y: np.ndarray, max_features: int = 30) -> list[str]:
    df_rank = comparar_metodos_seleccion(X_df, y)
    significativas = df_rank[df_rank["anova_p_val"] < 0.05]
    if len(significativas) < 4:
        significativas = df_rank

    candidatas = significativas["caracteristica"].tolist()
    matriz_corr = X_df[candidatas].corr().abs()

    seleccionadas = []
    for feat in candidatas:
        if all(matriz_corr.loc[feat, sel] < 0.90 for sel in seleccionadas):
            seleccionadas.append(feat)
        if len(seleccionadas) >= max_features:
            break
    return seleccionadas

# =====================================================================
# 2. MODELOS Y GRÁFICAS
# =====================================================================
def calcular_metricas(y_true, y_pred) -> dict:
    """Accuracy y precision / recall / F1 con promedio macro (las 3 clases pesan igual)."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }

def obtener_modelos():
    return {
        "SVM_RBF": CalibratedClassifierCV(SVC(kernel="rbf", C=10.0, gamma="scale", random_state=42), ensemble=False),
        "Random_Forest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
    }

def graficar_roc_multiclase(y_true, y_probs, classes, nombre_modelo):
    y_bin = label_binarize(y_true, classes=classes)
    n_classes = len(classes)
    fpr, tpr, roc_auc = dict(), dict(), dict()

    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_bin[:, i], y_probs[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    fpr["micro"], tpr["micro"], _ = roc_curve(y_bin.ravel(), y_probs.ravel())
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

    plt.figure(figsize=(8, 6))
    colors = ['aqua', 'darkorange', 'cornflowerblue']
    for i, color, cls in zip(range(n_classes), colors, classes):
        plt.plot(fpr[i], tpr[i], color=color, lw=2, label=f'ROC {cls} (AUC = {roc_auc[i]:.3f})')
    
    plt.plot(fpr["micro"], tpr["micro"], color='deeppink', linestyle=':', lw=2,
             label=f'Micro-average (AUC = {roc_auc["micro"]:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0]); plt.ylim([0.0, 1.05])
    plt.xlabel('Falsos Positivos (FPR)'); plt.ylabel('Verdaderos Positivos (TPR)')
    plt.title(f'Curva ROC One-vs-Rest - {nombre_modelo}')
    plt.legend(loc="lower right"); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(FIGURES_DIR / f"roc_{nombre_modelo}.png", dpi=300); plt.close()

def graficar_confusion(y_true, y_pred, nombre_modelo):
    cm = confusion_matrix(y_true, y_pred, labels=CLASES)
    plt.figure(figsize=(6.5, 5.2))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASES, yticklabels=CLASES)
    plt.title(f"Matriz de Confusión LOSO - {nombre_modelo}")
    plt.xlabel("Predicción"); plt.ylabel("Real")
    plt.tight_layout(); plt.savefig(FIGURES_DIR / f"confusion_{nombre_modelo}.png", dpi=300); plt.close()

def graficar_boxplots(dataset: pd.DataFrame, top_features: list[str]):
    if not top_features: return
    feats_plot = top_features[:4]
    fig, axes = plt.subplots(1, len(feats_plot), figsize=(15, 4))
    if len(feats_plot) == 1: axes = [axes]
    for ax, feat in zip(axes, feats_plot):
        sns.boxplot(data=dataset, x="movimiento", y=feat, order=CLASES, ax=ax, palette="Set2")
        ax.set_title(f"{feat}", fontsize=10); ax.set_xlabel("")
        ax.tick_params(axis='x', rotation=15)
    plt.tight_layout(); plt.savefig(FIGURES_DIR / "boxplots_top_features.png", dpi=300); plt.close()

# =====================================================================
# 3. PIPELINE PRINCIPAL
# =====================================================================
def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Cargando datos...")
    ruta_processed = DATA_PROCESSED_DIR / "features_ventanas.csv"
    
    if ruta_processed.exists():
        print(f"   -> Usando dataset procesado: {ruta_processed.name}")
        dataset = pd.read_csv(ruta_processed)
    else:
        print("   -> No se encontró dataset procesado. Procesando desde data/raw...")
        dataset = construir_dataset_completo(DATA_RAW_DIR)
        
        # (Opcional) Guardarlo para la próxima vez
        DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        dataset.to_csv(ruta_processed, index=False)
        print(f"   -> Guardado en {ruta_processed.name} para futuros entrenamientos.")

    sujetos = dataset["sujeto"].to_numpy()
    y = dataset["movimiento"].to_numpy()
    X_full = dataset[FEATURE_NAMES] # Solo las 232 features de ML

    print(f"   -> Total ventanas: {len(dataset)} | Sujetos: {len(np.unique(sujetos))}")
    splits = list(LeaveOneGroupOut().split(X_full, y, groups=sujetos))

    # La selección de características solo depende del fold: se calcula una vez y la usan todos los modelos
    print("   -> Seleccionando características en cada fold (una sola vez)...")
    cols_folds = [seleccionar_caracteristicas(X_full.iloc[tr], y[tr], max_features=30) for tr, _ in splits]

    # ---- A. CLASIFICADOR SUPERVISADO (3 Clases) ----
    print("\n2. Entrenando Clasificador Supervisado (Normal / Tándem / Puntillas)...")
    modelos = obtener_modelos()
    predicciones_por_modelo = {}
    resumen_metricas, metricas_por_clase = [], []

    for nombre in modelos:
        y_true_all, y_pred_all, y_prob_all = [], [], []
        metricas_folds = []   # una fila por sujeto (cada fold deja un sujeto fuera)

        for k, (train_idx, test_idx) in enumerate(splits):
            X_train_df, y_train = X_full.iloc[train_idx], y[train_idx]
            X_test_df, y_test = X_full.iloc[test_idx], y[test_idx]

            # Selección de características (DENTRO del LOSO para no hacer trampa; ya calculada arriba)
            cols = cols_folds[k]
            
            scaler = StandardScaler()
            X_train_sc = scaler.fit_transform(X_train_df[cols])
            X_test_sc = scaler.transform(X_test_df[cols])

            clf = obtener_modelos()[nombre]
            clf.fit(X_train_sc, y_train)
            
            y_pred_fold = clf.predict(X_test_sc)
            y_true_all.extend(y_test)
            y_pred_all.extend(y_pred_fold)
            metricas_folds.append(calcular_metricas(y_test, y_pred_fold))
            
            probs = clf.predict_proba(X_test_sc)
            classes_order = clf.classes_
            probs_ordered = np.zeros((len(probs), len(CLASES)))
            for i, cls in enumerate(CLASES):
                if cls in classes_order:
                    probs_ordered[:, i] = probs[:, np.where(classes_order == cls)[0][0]]
            y_prob_all.extend(probs_ordered)

        y_true_arr = np.array(y_true_all)
        y_pred_arr = np.array(y_pred_all)
        y_prob_arr = np.array(y_prob_all)
        predicciones_por_modelo[nombre] = (y_true_arr, y_pred_arr)

        met = calcular_metricas(y_true_arr, y_pred_arr)
        print(f"   - {nombre:<13} | Accuracy: {met['accuracy']:.4f} | Precision: {met['precision_macro']:.4f}"
              f" | Recall: {met['recall_macro']:.4f} | F1: {met['f1_macro']:.4f}")

        df_folds = pd.DataFrame(metricas_folds)
        print("     por sujeto (media ± desv): " + " | ".join(
            f"{m}: {df_folds[m].mean():.3f}±{df_folds[m].std():.3f}" for m in df_folds.columns))
        print(classification_report(y_true_arr, y_pred_arr, labels=CLASES, digits=3, zero_division=0))

        for m, valor in met.items():
            resumen_metricas.append({
                "modelo": nombre, "metrica": m, "global": valor,
                "media_por_sujeto": df_folds[m].mean(), "desv_por_sujeto": df_folds[m].std(),
            })
        reporte = classification_report(y_true_arr, y_pred_arr, labels=CLASES, output_dict=True, zero_division=0)
        for cls in CLASES:
            metricas_por_clase.append({
                "modelo": nombre, "clase": cls, "precision": reporte[cls]["precision"],
                "recall": reporte[cls]["recall"], "f1": reporte[cls]["f1-score"],
                "muestras": int(reporte[cls]["support"]),
            })
        
        graficar_confusion(y_true_arr, y_pred_arr, nombre)
        graficar_roc_multiclase(y_true_arr, y_prob_arr, CLASES, nombre)

    pd.DataFrame(resumen_metricas).to_csv(RESULTS_DIR / "metricas_clasificacion.csv", index=False)
    pd.DataFrame(metricas_por_clase).to_csv(RESULTS_DIR / "metricas_por_clase.csv", index=False)
    print(f"   -> Métricas guardadas en: {RESULTS_DIR}")

    # ---- B. MODELO FINAL (Guardar Artefacto) ----
    print("\n3. Entrenando modelo final (SVM) para guardar...")
    cols_finales = seleccionar_caracteristicas(X_full, y, max_features=30)
    print("\n=== CARACTERÍSTICAS SELECCIONADAS PARA EL MODELO FINAL ===")
    for i, feat in enumerate(cols_finales, 1):
        print(f"{i}. {feat}")
    print("========================================================\n")
    scaler_final = StandardScaler()
    X_final_sc = scaler_final.fit_transform(X_full[cols_finales])
    
    model_final = obtener_modelos()["SVM_RBF"] # o "Random_Forest"
    model_final.fit(X_final_sc, y)

    artefacto = {
        "model": model_final, "scaler": scaler_final, "selected_features": cols_finales,
        "classes": CLASES, "fs": FS, "window_size": WINDOW_SIZE, "step_size": STEP_SIZE
    }
    joblib.dump(artefacto, MODEL_PATH)
    print(f"   -> Artefacto guardado en: {MODEL_PATH}")
    graficar_boxplots(dataset, cols_finales)

    # ---- C. DETECTOR ONE-CLASS (Desviación de la normalidad) ----
    print("\n4. Entrenando Detector One-Class (Desviación de marcha normal)...")
    auc_scores = []
    y_true_oc, y_pred_oc = [], []   # 1 = anomalía (tándem o puntillas)
    
    for k, (train_idx, test_idx) in enumerate(splits):
        X_train_df, y_train = X_full.iloc[train_idx], y[train_idx]
        X_test_df, y_test = X_full.iloc[test_idx], y[test_idx]
    
        # Entrenar SOLO con normales
        mask_normal = (y_train == "normal")
        X_train_normal = X_train_df[mask_normal]
    
        cols_oc = cols_folds[k]   # mismas características que el clasificador (ya calculadas)
        scaler_oc = StandardScaler()
        X_train_oc_sc = scaler_oc.fit_transform(X_train_normal[cols_oc])
        X_test_oc_sc = scaler_oc.transform(X_test_df[cols_oc])
    
        clf_oc = IsolationForest(contamination=0.1, random_state=42)
        clf_oc.fit(X_train_oc_sc)
    
        scores = clf_oc.decision_function(X_test_oc_sc)
        y_test_bin = (y_test != "normal").astype(int)
        y_true_oc.extend(y_test_bin)
        y_pred_oc.extend((clf_oc.predict(X_test_oc_sc) == -1).astype(int))
    
        if len(np.unique(y_test_bin)) > 1:
            auc_oc = roc_auc_score(y_test_bin, -scores)
            auc_scores.append(auc_oc)
    
    # Graficar ROC del último fold One-Class
    if len(np.unique(y_test_bin)) > 1:
        fpr, tpr, _ = roc_curve(y_test_bin, -scores)
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkgreen', lw=2, label=f'ROC (AUC = {auc_oc:.3f})')
        plt.plot([0, 1], [0, 1], 'k--', lw=2)
        plt.xlabel('Falsos Positivos (Normal clasificado como Anomalía)')
        plt.ylabel('Verdaderos Positivos (Anomalía detectada)')
        plt.title('Curva ROC - Detección de Desviación (One-Class)')
        plt.legend(loc="lower right"); plt.grid(alpha=0.3)
        plt.tight_layout(); plt.savefig(FIGURES_DIR / "roc_one_class.png", dpi=300); plt.close()
    
    print(f"   -> AUC medio para detección de desviaciones: {np.mean(auc_scores):.4f}")
    y_true_oc, y_pred_oc = np.array(y_true_oc), np.array(y_pred_oc)
    print(f"   -> Accuracy: {accuracy_score(y_true_oc, y_pred_oc):.4f}"
          f" | Precision (anomalía): {precision_score(y_true_oc, y_pred_oc, zero_division=0):.4f}"
          f" | Recall (anomalía): {recall_score(y_true_oc, y_pred_oc, zero_division=0):.4f}"
          f" | F1: {f1_score(y_true_oc, y_pred_oc, zero_division=0):.4f}")

    # ---- D. TABLA DE PARÁMETROS BIOMECÁNICOS ----
    print("\n5. Exportando tabla de parámetros biomecánicos...")
    if all(col in dataset.columns for col in COLS_BIOMECANICAS):
    # 1) Tabla completa por movimiento y variante (para tus resultados y gráficas)
        tabla_bio = dataset.groupby(["movimiento", "variante"])[COLS_BIOMECANICAS].mean().reset_index()
        ruta_bio = RESULTS_DIR / "tabla_parametros_biomecanicos.csv"
        tabla_bio.to_csv(ruta_bio, index=False)
        print(f"   -> Tabla guardada en: {ruta_bio}")

    # 2) Referencia global normal (media y std de toda la clase 'normal' para la GUI)
        df_norm = dataset[dataset["movimiento"] == "normal"][COLS_BIOMECANICAS]
        ref_normal = pd.DataFrame({
            "metrica": COLS_BIOMECANICAS,
            "media": df_norm.mean().values,
            "std": df_norm.std().values
    })
        ruta_ref = RESULTS_DIR / "referencia_normal.csv"
        ref_normal.to_csv(ruta_ref, index=False)
        print(f"   -> Referencia normal guardada en: {ruta_ref}")

    print("\n¡Proceso terminado! Revisa la carpeta 'results/' y 'results/figures/'.")

if __name__ == "__main__":
    main()
