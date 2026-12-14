# GaitAnalysis-WT9011DCL-Biomedica

Sistema portátil para la adquisición, procesamiento y clasificación de patrones de marcha mediante cuatro sensores inerciales **WT9011DCL**. El proyecto forma parte de un trabajo de Física Biomédica en instrumentación y utiliza Python, BLE y aprendizaje automático para analizar marcha normal, tándem y de puntillas.

## Características

- Conexión simultánea a cuatro sensores BLE.
- Adquisición coordinada de aceleración y velocidad angular.
- Protocolo configurable de 27 tomas por sujeto.
- Filtrado Butterworth, extracción de ventanas y características temporales/espectrales.
- Cálculo de parámetross biomecánicas.
- Clasificación con SVM RBF y Random Forest mediante validación Leave-One-Subject-Out.
- Interfaz gráfica PyQt6 para adquisición y visualización en tiempo real.

## Requisitos

- Python 3.10 o superior.
- Sistema operativo con soporte de Bluetooth Low Energy.
- Cuatro sensores WT9011DCL.
- Permisos del sistema para escanear y conectar dispositivos BLE.

Dependencias principales:

- NumPy, SciPy y pandas.
- scikit-learn y joblib.
- Matplotlib y seaborn.
- Bleak.
- PyQt6.

Instalación de paquetes para Linux:

```bash
sudo apt update
sudo apt install python3 python3-venv python3-pip
```

## Instalación

1. Clona el repositorio:

```bash
git clone https://github.com/itzelolv/GaitAnanlysis-WT9011DCL-Biomedica.git
cd GaitAnanlysis-WT9011DCL-Biomedica
```

2. Crea y activa un entorno virtual:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

En Windows PowerShell:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

3. Instala las dependencias:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Configuración inicial

Antes de adquirir datos, configura el sujeto y las direcciones MAC de los sensores.

### 1. Identificar los sensores

Durante este paso debes encender únicamente el sensor que vas a asignar a un rol. Apaga los demás para que el escaneo encuentre un solo dispositivo BLE:*

```bash
python -m src.test_multi_ble
```

También puede ejecutarse como script:

```bash
python src/test_multi_ble.py
```

El menú permite:

1. Consultar el mapeo actual.
2. Asignar cada sensor físico a un rol anatómico.
3. Probar la conexión simultánea.
4. Resetear el mapeo.

Los roles son `foot`, `calf`, `thigh` y `waist`. El mapeo se guarda en `data/raw/sensor_roles.json`. Después prueba las cuatro conexiones; el programa puede imprimir un bloque listo para copiar a `SENSOR_ROLES`.

### 2. Configurar direcciones y protocolo

Edita `src/config.py`:

- `SENSOR_ROLES`: MAC, rol y etiqueta de cada sensor.
- `SUJETO`: identificador del sujeto, por ejemplo `S20`.
- `FS`: frecuencia de muestreo, configurada en 50 Hz.
- `WINDOW_SIZE` y `STEP_SIZE`: tamaño y avance de las ventanas.
- `CLASES`, `VARIANTES` y `DURACION_TRIAL_S`: protocolo experimental.

Las direcciones BLE usadas por el proyecto también deben coincidir con `UUID_DATOS` y `UUID_COMANDO`.

## Uso

### A. Probar la conectividad

Enciende los cuatro sensores y ejecuta:

```bash
python -m src.test_multi_ble
```

Una prueba simultánea exitosa debe indicar las muestras recibidas y una frecuencia cercana a 50 Hz por sensor.

### B. Adquirir tomas experimentales

Configura `SUJETO` y las MACs, enciende los sensores y ejecuta:

```bash
python -m src.acquisition
```

La adquisición sigue 27 combinaciones:

- 3 clases: `normal`, `tandem`, `tiptoe`.
- 3 velocidades: `slow`, `comfortable`, `fast`.
- 3 repeticiones por combinación.

Por toma se guardan 25 segundos útiles dentro de un archivo completo de aproximadamente 35 segundos. Los primeros cinco segundos y los últimos cinco segundos se marcan como fuera del tramo útil mediante la columna `en_trial`.

Nombres de archivo:

```text
data/raw/S20_waist_normal_comfortable_r01.csv
data/raw/S20_thigh_normal_comfortable_r01.csv
data/raw/S20_calf_normal_comfortable_r01.csv
data/raw/S20_foot_normal_comfortable_r01.csv
```

Cada archivo contiene las columnas:

```text
ax, ay, az, gx, gy, gz, en_trial, clase, variante, repeticion
```

Las columnas `ax`, `ay`, `az` están en g y las columnas `gx`, `gy`, `gz` están en grados por segundo.

### C. Procesar los datos

Construye el dataset de características desde los CSV de `data/raw`:

```bash
python -m src.processing
```

Se generan:

- `data/processed/features_ventanas.csv`: una fila por ventana.
- `data/processed/calidad_tomas.csv`: tomas omitidas o con avisos (si no hay ningun problema el archivo está vacio).

El procesamiento:

1. Filtra los seis ejes con Butterworth.
2. Descarta el inicio o el final según `en_trial`.
3. Forma ventanas de 2 segundos con 34% de desplazamiento efectivo.
4. Extrae 58 características por sensor.
5. Construye 232 características de movimiento más seis métricas biomecánicas.

La calibración estática está implementada en `processing.py`, pero `USAR_CALIBRACION` aparece desactivada por defecto para este trabajo. Los archivos esperados para activarla son `data/raw/calibracion/S20_[rol]_calib.csv`.

### D. Entrenar y evaluar los modelos

Ejecuta:

```bash
python -m src.train
```

El entrenamiento puede usar `data/processed/features_ventanas.csv`; si no existe, llama automáticamente al procesamiento sobre `data/raw`.

Resultados:

- `models/gait_pipeline.joblib`: modelo final, escalador y características seleccionadas.
- `results/metricas_clasificacion.csv`: métricas globales y por sujeto.
- `results/metricas_por_clase.csv`: precisión, recall y F1 por clase.
- `results/tabla_parametros_biomecanicos.csv`: parámetros promedio.
- `results/referencia_normal.csv`: referencia de marcha normal.
- `results/figures/`: matrices de confusión, curvas ROC y boxplots.

La evaluación supervisada usa Leave-One-Subject-Out (LOSO), de modo que el sujeto de prueba no participa en el entrenamiento de ese fold.

### E. Ejecutar la interfaz gráfica

Con el modelo entrenado disponible en `models/gait_pipeline.joblib`:

```bash
python -m src.interfaz
```

La interfaz permite:

- Conectar los cuatro sensores por BLE.
- Mostrar señales y gráficos en tiempo real.
- Clasificar ventanas deslizantes.
- Estimar métricas biomecánicas.
- Cargar archivos CSV existentes desde `data/test_samples` o `data/raw`.
- Guardar capturas de tiempo real en `data/real_time_data`.

## Estructura del repositorio

```text
.
├── src/
│   ├── acquisition.py       # Adquisición automática de los trials por consola
│   ├── config.py            # Rutas, sensores, muestreo y parámetros globales
│   ├── interfaz.py          # Interfaz PyQt6 y monitoreo en tiempo real
│   ├── processing.py        # Filtrado, características y métricas biomecánicas
│   ├── sensor_ble.py        # Utilidades adicionales de comunicación BLE
│   ├── test_multi_ble.py    # Identificación y prueba simultánea de sensores
│   ├── train.py             # Validación, modelos y exportación del artefacto
│   └── wt9011.py            # Decodificación del protocolo WT9011
├── data/
│   ├── raw/                 # Capturas originales por sujeto y sensor
│   ├── processed/           # Dataset de características y calidad
│   ├── real_time_data/      # Capturas generadas por la interfaz
│   └── test_samples/        # Ejemplos CSV para pruebas
├── models/                  # Modelo entrenado gait_pipeline.joblib
├── results/                 # Métricas, tablas y figuras
├── assets/                  # Recursos gráficos y diagramas
├── docs/                    # Documentación adicional
└── requirements.txt         # Dependencias de Python
```

## Solución de problemas

### No se encuentra un sensor

- Verifica que esté encendido y cerca del equipo.
- Apaga conexiones existentes con celulares u otras computadoras.
- Confirma la dirección en `SENSOR_ROLES` y `data/raw/sensor_roles.json`.
- Repite el escaneo con `python -m src.test_multi_ble`.

### Falta de permisos BLE en Linux

Prueba ejecutar el entorno desde una sesión gráfica con permisos normales de Bluetooth. Si el sistema requiere configuración adicional de BlueZ, ejecuta el programa desde el usuario que tenga permisos sobre el adaptador BLE.

### El modelo no se encuentra

Entrena primero:

```bash
python -m src.train
```

También puede verificarse que exista `models/gait_pipeline.joblib`.

### Datos incompletos o tomas omitidas

Revisa `data/processed/calidad_tomas.csv`. Las tomas pueden omitirse si falta un sensor, si el tramo útil es demasiado corto o si una grabación no puede decodificarse.
