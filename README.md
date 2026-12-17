# ml-climate-dentifier

Clasificador de clima y momento del día desde una cámara IP en tiempo real. Clasifica el momento del día (Day/Evening/Night) y el clima (Clear/Cloudy/Partly Cloudy) usando una CNN de doble cabeza con TensorFlow/Keras.

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow)](https://tensorflow.org)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv)](https://opencv.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Contenido

- [Características](#características)
- [Arquitectura](#arquitectura)
- [Stack](#stack)
- [Estructura del repositorio](#estructura-del-repositorio)
- [Instalación](#instalación)
- [Uso](#uso)
- [Configuración](#configuración)
- [Tests / CI](#tests--ci)
- [Dataset](#dataset)
- [Modelos](#modelos)
- [Rendimiento esperado](#rendimiento-esperado)
- [Roadmap](#roadmap)
- [Licencia](#licencia)

## Características

- Clasificación en tiempo real de **dos atributos independientes** de la escena:

| Atributo | Clases |
|----------|--------|
| **Momento del día** (`Time of Day`) | Day, Evening, Night |
| **Clima** (`Weather`) | Clear, Cloudy, Partly Cloudy |

- Arquitectura **dual-head** (v2): dos softmax independientes, una por atributo.
- **Sample-weight masking** para entrenar con etiquetas parciales (imágenes con solo label de tiempo o de clima).
- Backbone alternativo **MobileNetV2** (transfer learning) para datasets pequeños.
- Pipeline de inferencia con frame skipping, smoothing temporal de probabilidades, abstención por umbral y reconexión automática con exponential backoff.
- Overlay OpenCV con porcentajes de confianza, grabación opcional de video y recorte configurable del frame (mitad inferior).
- Dataset de ~1,430 imágenes etiquetadas manualmente (Jul–Sep 2024).
- Scripts de captura periódica (ffmpeg) y etiquetado por timestamp.
- Docker listo para deploy y suite de tests pytest.

## Arquitectura

### El problema en v1 (solucionado)

La versión 1 entrenaba un modelo con **una sola softmax de 6 clases** donde `Day`, `Evening`, `Night`, `Clear`, `Cloudy` y `Partly Cloudy` **competían entre sí**. Esto no tiene sentido semántico: el momento del día y el clima son atributos independientes. Una imagen puede ser "Day" y "Clear" simultáneamente.

### Solución: Dual-Head Architecture (v2)

```mermaid
flowchart TD
    SUB[Input 150x150x3] --> C1[Conv2D 32, 3x3, ReLU + BatchNorm + MaxPool 2x2]
    C1 --> C2[Conv2D 64, 3x3, ReLU + BatchNorm + MaxPool 2x2]
    C2 --> C3[Conv2D 128, 3x3, ReLU + BatchNorm + MaxPool 2x2]
    C3 --> C4[Conv2D 256, 3x3, ReLU + BatchNorm + MaxPool 2x2]
    C4 --> FL[Flatten → Dense 256, ReLU, Dropout 0.5 → Dense 128, ReLU, Dropout 0.3]
    FL --> TH[time_head: Dense 3, softmax<br/>Day / Evening / Night]
    FL --> WH[weather_head: Dense 3, softmax<br/>Clear / Cloudy / Partly Cloudy]
```

El modelo tiene **dos cabezas de salida independientes**, cada una con su propia softmax. **Pérdida combinada enmascarada**:

```
Loss = MaskedCE(time_labels, time_pred)
     + MaskedCE(weather_labels, weather_pred)
```

`MaskedCategoricalCrossentropy` (`training/losses.py`) ignora las filas one-hot
todo-cero (atributo desconocido) y normaliza por la suma de muestras conocidas
del lote (`sum(mask * CE) / max(sum(mask), 1)`), evitando diluir el gradiente en
lotes con pocas etiquetas de clima. `MaskedCategoricalAccuracy` hace lo mismo
para las métricas: las muestras sin etiqueta no cuentan como clase 0.

### Masking de etiquetas parciales

Para entrenar con datos parcialmente etiquetados, el `DualDataGenerator` emite
un one-hot todo-cero para el atributo desconocido (p. ej., una imagen de
`dataset/day/` tiene `time_label` conocido y `weather_label` desconocido):

- Imágenes de `dataset/day/`: solo contribuyen a la pérdida/métrica de tiempo.
- Imágenes de `dataset/clear/`: solo contribuyen a la pérdida/métrica de clima.

`MaskedCategoricalCrossentropy` y `MaskedCategoricalAccuracy` interpretan la fila
todo-cero como "desconocido" y la excluyen, permitiendo usar **todas las
imágenes disponibles** sin necesidad de tener ambas etiquetas. El generador es un
`PyDataset` que devuelve `(X, y_dict)`; no se pasa `sample_weight` a `fit()`.

### Pipeline de inferencia en vivo

```mermaid
flowchart TD
    CAM[Cámara IP HTTP/RTSP] --> STR[Streamer.read<br/>reconexión exponencial 1s a 60s]
    STR --> SKIP{¿frame_skip?}
    SKIP -->|sí| PRED[Predictor.predict<br/>ROI + RGB + CNN dual-head]
    SKIP -->|no| LAST[Usar última predicción]
    PRED --> SMOOTH[Smoothing temporal<br/>promedio de probabilidades]
    LAST --> SMOOTH
    SMOOTH --> VIZ[Visualizer.draw<br/>overlay de texto]
    VIZ --> SHOW[cv2.imshow + VideoWriter opcional]
```

### Contrato de preprocesado

Entrenamiento e inferencia usan el mismo módulo compartido
(`common/preprocessing.py`):

- **Color**: las imágenes de disco se cargan en RGB y los frames de OpenCV se
  convierten explícitamente de BGR a RGB antes de cualquier transformación.
- **ROI**: si `crop.enabled` es `true`, se aplica el recorte configurado
  (`crop.region: bottom_half`) tanto a las imágenes de entrenamiento como a los
  frames en vivo. El `Predictor` aplica la ROI; `app.py` ya no recorta por su
  cuenta.
- **Tamaño**: ambas rutas redimensionan al mismo `model.input_size` con la misma
  interpolación.
- **Rango**: la entrada canónica del modelo es `float32` en `[0, 1]`.

Existe un test de paridad (`tests/test_preprocessing.py`) que verifica que la
misma imagen produce tensores equivalentes por la ruta offline y por la ruta de
cámara.

### Augmentación y baselines

- **Augmentación** (`training/augmentation.py`): flip horizontal, rotación, zoom y
  desplazamiento con RNG semillado. El brillo global está **desactivado por
  defecto** (`AugmentConfig.brightness_range=None`) para no alterar la señal de
  momento del día; puede activarse explícitamente si un experimento lo justifica.
  Todo tensor permanece en `[0, 1]` y `float32`.
- **Baselines** (`training/baselines.py`): mayoría por atributo y regresión
  logística sobre 8 features simples (RGB medias, luminancia media/desviación,
  proporción azul, saturación y textura). `evaluate_baselines(train_gen, eval_gen)`
  entrena y evalúa ambos sobre el mismo split respetando etiquetas parciales y
  devuelve métricas con el mismo contrato que `training.evaluate`.

### Backbones disponibles y comparación

| `--backbone` | Descripción | Uso |
|--------------|-------------|-----|
| `cnn` | CNN legacy con `Flatten -> Dense` (~5,7M parámetros) | Línea base histórica |
| `cnn_gap` | CNN compacta con `GlobalAveragePooling2D` (muchos menos parámetros) | Candidata principal CPU/datos pequeños |
| `mobilenetv2` | MobileNetV2 ImageNet con normalización `[0,1] -> [-1,1]` integrada | Transfer learning congelado o fine-tuning |

```bash
# CNN compacta con GAP
python -m training.train --backbone cnn_gap

# MobileNetV2 congelada
python -m training.train --backbone mobilenetv2

# Fine-tuning selectivo de las últimas 20 capas (BN quedan congeladas)
python -m training.train --backbone mobilenetv2 --fine-tune-layers 20

# Entrenar solo una cabeza (comparar modelos independientes vs multi-task)
python -m training.train --backbone cnn_gap --task time
python -m training.train --backbone cnn_gap --task weather

# Pérdida enmascarada con pesos de clase balanceados por tarea
python -m training.train --backbone cnn_gap --class-weights
```

`--task time|weather` pone a cero (one-hot desconocido) el atributo no entrenado;
`--class-weights` calcula pesos balanceados ignorando filas sin etiqueta y los
aplica dentro de `MaskedCategoricalCrossentropy`.

## Stack

| Paquete | Versión | Propósito |
|---------|---------|-----------|
| `tensorflow` | 2.20–2.22 | Entrenamiento e inferencia del modelo |
| `opencv-python` | 4.x | Captura de video, procesamiento, visualización |
| `numpy` | 2.x | Operaciones numéricas |
| `matplotlib` | 3.x | Gráficas de entrenamiento |
| `scikit-learn` | 1.x | Métricas de evaluación (confusion matrix, classification report) |
| `seaborn` | 0.13+ | Visualización de matrices de confusión |
| `Pillow` | 11.1 | Procesamiento de imágenes |
| `python-dotenv` | 1.x | Carga de variables de entorno |
| `pyyaml` | 6.x | Parseo de `config.yaml` |

## Estructura del repositorio

```
ml-climate-dentifier/
├── app.py                      # Entry point: clasificación en tiempo real
├── config.yaml                 # Configuración centralizada (YAML)
├── constants.py
├── datasets/                   # Contrato de datos: manifest, splits, import legacy
│   ├── __init__.py
│   ├── manifest.py             # Registro por captura, hashes, calidad, dedup
│   ├── splits.py               # Splits congelados sin fuga por grupo/hash + soporte
│   ├── legacy.py               # Migración dataset/<clase>/ -> manifest CSV
│   └── cli.py                  # python -m datasets.cli import-legacy|validate|split
├── common/                     # Helpers compartidos (training + inference + scripts)
│   ├── __init__.py
│   ├── config.py               # Carga/validación YAML + overrides de .env
│   ├── data.py                 # Labels, iteración de imágenes, re-export de preprocesado
│   ├── model_manifest.py       # Contrato sidecar de modelos (.manifest.json)
│   ├── preprocessing.py        # Contrato RGB/ROI/resize único train+inferencia
│   └── security.py             # Redacción de credenciales en URLs
├── requirements.txt            # Dependencias Python
├── pyproject.toml              # Metadata del proyecto + pytest/ruff/mypy/vulture config
├── Dockerfile                  # Imagen Docker headless no-root (python:3.11-slim)
├── Makefile                    # Comandos comunes (run, train, test, docker)
├── inference/                  # Paquete de inferencia en vivo
│   ├── __init__.py
│   ├── config.py               # Re-exporta common.config
│   ├── predictor.py            # Carga del modelo, predict, smoothing temporal
│   ├── streamer.py             # Captura de cámara con reconexión exponencial
│   └── visualizer.py           # Overlay OpenCV, display, grabación
├── training/                   # Paquete de entrenamiento
│   ├── __init__.py
│   ├── model.py                # Arquitectura CNN / MobileNetV2 dual-head
│   ├── losses.py               # Pérdida/métrica enmascaradas para labels parciales
│   ├── augmentation.py         # Augmentación geométrica reproducible sin brillo por defecto
│   ├── baselines.py            # Baselines mayoría + features color/brillo/textura
│   ├── registry.py             # Runs, gates, champion/rollback y model card
│   ├── export.py               # Export a SavedModel/TFLite
│   ├── cli.py                  # python -m training.cli train|evaluate|baseline|promote|rollback|export
│   ├── dataset.py              # DualDataGenerator (PyDataset) con labels parciales
│   ├── train.py                # Loop de entrenamiento con callbacks y manifest
│   └── evaluate.py             # Matrices de confusión, classification reports
├── scripts/                    # Utilidades
│   ├── build_dataset.py        # Solo analiza el dataset raw (export combinado deshabilitado)
│   ├── label_captures.py       # Etiqueta captures/ por timestamp (symlinks absolutos)
│   ├── capture.py              # Captura periódica atómica, validada y con metadata
│   └── capture.sh              # Wrapper shell legacy mínimo via ffmpeg
├── tests/                      # Suite de tests (pytest)
│   ├── __init__.py
│   ├── conftest.py             # sys.path para importar scripts/
│   ├── test_common.py          # Tests de common/ (labels, imágenes, config)
│   ├── test_config.py          # Tests de validación de configuración
│   ├── test_security.py        # Tests de redacción de credenciales
│   ├── test_preprocessing.py   # Paridad offline/vivo y ROI
│   ├── test_manifest.py        # Contrato de modelo (manifest)
│   ├── test_dataset.py         # Tests del DualDataGenerator
│   ├── test_model.py           # Arquitectura, pérdida/métrica enmascaradas
│   ├── test_model_variants.py  # CNN GAP, fine-tuning, pesos de clase y task masking
│   ├── test_predictor.py       # Smoothing, umbrales, abstención y reset
│   ├── test_streamer.py        # Estados, reconexión y redacción
│   ├── test_visualizer.py      # Overlay seguro y modo headless
│   ├── test_dataset_manifest.py # Manifest, hashes, dedup, import legacy y validación
│   ├── test_splits.py          # Splits congelados sin fuga y soporte por clase
│   ├── test_evaluate.py        # Métricas, clases ausentes, calibración y export
│   ├── test_augmentation.py    # Augmentación reproducible, rango y brillo opt-in
│   ├── test_baselines.py       # Features y baselines con labels parciales
│   ├── test_registry_cli.py    # Gates, promoción/rollback, model card, export y CLI
│   ├── test_dataset_manifest_training.py # Consumo de splits congelados en training
│   ├── test_capture.py         # Captura atómica, reintentos, metadata y retención
│   └── test_scripts.py         # Tests de scripts (build_dataset, label_captures)
├── models/                     # Modelos .keras entrenados + manifests (gitignored)
├── dataset/                    # Dataset RAW (gitignored)
├── captures/                   # Capturas periódicas (gitignored)
├── .env.example                # Template de variables de entorno
├── .gitignore
└── README.md
```

## Instalación

### Requisitos

- Python 3.11+.
- pip.
- OpenCV (vía pip, pero necesita `libgl1` en Linux).
- Opcional: GPU con CUDA para entrenar más rápido.

### Pasos

```bash
# 1. Clonar
git clone https://github.com/bi0punk/ml-climate-dentifier
cd ml-climate-dentifier

# 2. (Recomendado) Crear virtualenv
python -m venv .venv
source .venv/bin/activate   # Linux/Mac
# .venv\Scripts\activate    # Windows

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Configurar entorno
cp .env.example .env
# Editar .env con URL de tu cámara y ruta del modelo

# 5. Verificar instalación
python -c "import cv2, tensorflow, numpy; print('OK')"
```

## Uso

### Inferencia en vivo

```bash
# Usando config.yaml por defecto
python app.py

# Con grabación de video activada
python app.py --record

# Con archivo de configuración personalizado
python app.py --config mi_config.yaml

# Sin ventana GUI (servidor/headless), usando video/archivo como fuente
python app.py --headless --source video.mp4 --max-frames 100
```

Controles: tecla `q` para salir (modo GUI). El proceso maneja `SIGINT`/`SIGTERM`
y libera cámara y grabador en un bloque `finally`. En modo `--headless` no se
crea ninguna ventana OpenCV; `--source` permite probar con archivos de video o
streams alternativos sin tocar `config.yaml`.

**Estados del stream**: `STARTING` → `ONLINE` → `DEGRADED` (fallo de lectura) →
`OFFLINE` (fallo de apertura). La reconexión es continua con backoff exponencial
+ jitter acotado (`camera.reconnect_delay` … `camera.max_reconnect_delay`), sin
exponer credenciales en logs. Al reconectar se reinicia el historial temporal del
`Predictor`.

**Frame Skip**: con `frame_skip=5`, si la cámara entrega 30fps, solo se predice ~6fps, reduciendo el uso de CPU/GPU 5x.

**Smoothing Temporal**: promedio de las **distribuciones de probabilidad** sobre una ventana deslizante de las últimas N predicciones. La etiqueta y confianza mostradas se derivan de la distribución suavizada (no de una moda con la confianza del frame actual). Ante reconexión se reinicia el historial.

**Abstención**: si la confianza suavizada es menor que `inference.confidence_threshold` (fracción `0.0–1.0`), el atributo se reporta como `unknown` con razón `low_confidence` en lugar de forzar una clase.

**Reconexión Automática**: si el stream se cae, el `Streamer` lo intenta de forma continua con exponential backoff y jitter: 1s → 2s → 4s → 8s ... hasta 60s máximo. La señal de apagado interrumpe la espera de forma segura.

**Grabación**: el `Visualizer` valida que el `VideoWriter` abra correctamente, usa el tamaño real del frame (sin deformar a la resolución de display), crea el directorio de salida si falta y clampa el overlay para que no se salga de la imagen.

### Model Type: single_6class vs dual_head

| Tipo | Descripción | Cuándo usarlo |
|------|-------------|---------------|
| `single_6class` | Una softmax de 6 salidas, `app.py` divide `[:3]` (time) y `[3:]` (weather) | Modelos v1 |
| `dual_head` | Dos softmax independientes de 3 salidas cada una | Modelos v2 (entrenados con `training.train` nuevo) |

### Entrenamiento

```bash
# Entrenamiento básico (CNN propia)
python -m training.train

# Entrenamiento reproducible con splits congelados del manifest
python -m training.train --manifest data/legacy_manifest.csv

# Especificar número de épocas y batch size
python -m training.train --epochs 50 --batch-size 64

# Transfer Learning con MobileNetV2
python -m training.train --backbone mobilenetv2

# Entrenar y evaluar al finalizar
python -m training.train --evaluate

# Dataset en otra ruta
python -m training.train --data-dir data/processed

# Guardar modelos en otra carpeta
python -m training.train --model-dir mi_carpeta
```

Parámetros:

| Flag | Default | Descripción |
|------|---------|-------------|
| `--config` | `config.yaml` | Configuración de la que se toman `model.input_size` y ROI (`crop`) |
| `--data-dir` | `dataset` | Ruta al dataset raw (flujo legacy) |
| `--manifest` | `null` | Manifest CSV con splits congelados; si se indica, entrena/evalúa con `train`/`val`/`test` persistidos |
| `--model-dir` | `runs` | Directorio raíz del registry; cada entrenamiento crea `runs/<run_id>/` |
| `--backbone` | `cnn` | Arquitectura: `cnn`, `cnn_gap` o `mobilenetv2` |
| `--task` | `both` | Cabeza(s) a entrenar: `both`, `time` o `weather` |
| `--class-weights` | `false` | Pesos de clase balanceados en la pérdida enmascarada |
| `--fine-tune-layers` | `0` | Últimas N capas de MobileNetV2 a descongelar (0 = base congelada) |
| `--batch-size` | `32` | Tamaño de lote |
| `--epochs` | `30` | Épocas máximas (early stopping puede parar antes) |
| `--learning-rate` | `0.001` | Tasa de aprendizaje inicial |
| `--patience` | `7` | Épocas sin mejora para early stopping |
| `--evaluate` | `false` | Ejecutar evaluación al finalizar |

Callbacks incluidos:

| Callback | Monitorea | Comportamiento |
|----------|-----------|----------------|
| **EarlyStopping** | `val_loss` | Detiene el entrenamiento si no mejora tras 7 épocas; restaura los mejores pesos |
| **ModelCheckpoint** | `val_loss` | Guarda el mejor modelo observado durante el entrenamiento |
| **ReduceLROnPlateau** | `val_loss` | Reduce la LR a la mitad si no hay mejora tras 3 épocas, mínimo `1e-6` |
| **CSVLogger** | — | Guarda todas las métricas por época en `training_log_TIMESTAMP.csv` |

Output del entrenamiento (un run autocontenido):

```
runs/
└── 20240710_120000/
    ├── best_model.keras               # Mejor modelo (val_loss mínimo)
    ├── best_model.manifest.json
    ├── model.keras                    # Modelo final (última época)
    ├── model.manifest.json
    ├── history.csv                    # Métricas por época
    ├── training_plot.png              # Gráficas de accuracy/loss
    ├── config.json                    # Configuración, seed, ROI y class weights
    ├── model_card.md                  # Contrato, métricas, baseline y limitaciones
    ├── metrics.json                   # Si --evaluate (o training.cli evaluate)
    ├── confusion_matrix_time.png
    ├── confusion_matrix_weather.png
    ├── baseline_metrics.json          # Si se ejecuta training.cli baseline
    ├── gate_report.json               # Si se intenta promover
    └── export/                        # Si se ejecuta training.cli export
```

Registry: `runs/registry.json` mantiene `champion`, `previous` e historial de
promociones/rollbacks. El champion apunta a un `run_id` inmutable; promover o
hacer rollback no altera los artefactos del run.

Cada `.keras` lleva un **manifest de contrato** (`<nombre>.manifest.json`) con:
tipo de modelo, backbone, `input_size`, color/rango de entrada, ROI, normalización
del backbone, orden de etiquetas de cada salida, semilla y fecha. El `Predictor`
valida este manifest contra `config.yaml` al arrancar y falla explícitamente si
el tamaño de entrada, las etiquetas, el ROI o el tipo de modelo no coinciden.
Los modelos legacy sin manifest requieren `model.allow_legacy: true` de forma
explícita. La carga en inferencia usa `compile=False` para no depender de la
pérdida custom.

MobileNetV2 incluye su propia capa `Rescaling` (`[0, 1] -> [-1, 1]`) para
respetar el preprocesado de ImageNet sin duplicar normalizaciones.

Si se usa `--evaluate`, al terminar se ejecuta la evaluación robusta de `training/evaluate.py`:

- métricas por atributo y clase con **soporte explícito**, incluyendo clases con soporte 0 sin romper la matriz;
- precision/recall/F1 por clase, macro-F1, balanced accuracy y exactitud global (solo filas con label conocido);
- matriz de confusión fija de 3×3 y exactitud conjunta solo en registros con ambos labels;
- calibración Brier/ECE y métricas de cobertura/abstenciones por umbral;
- `select_threshold()` para elegir umbral en **validation** (minimiza error con cobertura objetivo);
- exportación de `metrics.json` y matrices PNG (`confusion_matrix_time.png`, `confusion_matrix_weather.png`) con backend `Agg` sin `plt.show()` bloqueante cuando se indica `output_dir`.

### CLI de experimentos, gates y rollback

```bash
# Entrenamiento con run autocontenido (equivale a training.train, mismas flags)
python -m training.cli train --manifest data/legacy_manifest.csv --backbone cnn_gap --evaluate

# Evaluación de un run existente sobre el test congelado del manifest
python -m training.cli evaluate --run-dir runs/20240710_120000 --manifest data/legacy_manifest.csv

# Baselines deterministas sobre el mismo manifest (escribe baseline_metrics.json)
python -m training.cli baseline --manifest data/legacy_manifest.csv --run-dir runs/20240710_120000

# Promoción a champion: aplica gates y falla de forma explícita si no se cumplen
python -m training.cli promote --registry-dir runs --run-id 20240710_120000

# Rollback al champion anterior
python -m training.cli rollback --registry-dir runs

# Export a SavedModel y TFLite CPU (si la conversión está disponible)
python -m training.cli export --run-dir runs/20240710_120000
```

Gates por defecto en `training/registry.py` (negociables vía `--gates-json`):

- macro-F1 `time >= 0.90` y `weather >= 0.80`;
- recall por clase con soporte `> 0` `>= 0.70`;
- soporte mínimo por clase `>= 1`;
- coverage `>= 0.85`;
- mejora estricta sobre el baseline de features cuando se aporta `baseline_metrics`.

`promote` valida el run, escribe `gate_report.json` y solo actualiza el registry si
pasa; `rollback` intercambia `champion`/`previous` de forma atómica.

### Scripts

**build_dataset.py** — análisis del dataset raw. La exportación a 9 clases combinadas está **deshabilitada**: cada imagen histórica tiene como máximo un atributo etiquetado (tiempo O clima), por lo que duplicarla en las combinaciones del otro atributo inventaría etiquetas falsas. El script solo permite `--analyze`; cualquier intento de build termina con error explícito.

```bash
python scripts/build_dataset.py --analyze     # análisis sin modificar archivos
python scripts/build_dataset.py --raw-dir dataset --analyze
```

**Manifest de capturas (`datasets.cli`)** — registro CSV versionado con **una fila por imagen** y etiquetas parciales nullable (`light_label`, `sky_label` vacías cuando no se conocen). Incluye `image_id` estable por hash, `sha256`, `perceptual_hash` (dHash), `path` relativo al manifest, metadatos de captura/cámara/ROI/IR, estado de calidad, `group_id`, `split` y métricas básicas (`width`, `height`, `blur_score`, `exposure_mean`).

```bash
# Migrar dataset/<clase>/ a manifest sin inventar el atributo desconocido
python -m datasets.cli import-legacy --raw-dir dataset --output data/legacy_manifest.csv

# Auditar: duplicados por sha256, archivos faltantes, corruptos y hashes alterados
python -m datasets.cli validate --manifest data/legacy_manifest.csv

# Congelar splits por grupo (cámara/día) y hash, con semilla y reporte de soporte
python -m datasets.cli split --manifest data/legacy_manifest.csv --seed 42
# Bloquear si alguna clase no alcanza el soporte mínimo en test/valentrenamiento
python -m datasets.cli split --manifest data/legacy_manifest.csv --min-test-support 1
```

La migración legacy conserva `light_label` para directorios de tiempo y `sky_label` para directorios de clima, el otro atributo queda vacío; deduplica por `sha256` exacto, registra corruptos con `quality_status: corrupt` y asume UTC en nombres `capture_YYYYMMDD_HHMMSS` (el nombre histórico no incluye zona horaria). También se exponen como `make manifest-legacy`, `make manifest-validate` y `make manifest-split`.

El comando `split` agrupa mediante union-find todos los registros que comparten `group_id` o `sha256`, de modo que un mismo grupo/sesión o imagen duplicada nunca cae en splits distintos. Asigna un bloque completo por split de forma determinista con la semilla indicada, deja `split` vacío en registros no `ok` (p. ej. corruptos), guarda la asignación en el manifest y escribe un sidecar `<manifest>.split.json` con `split_id`, hash de asignación, tamaños, componentes, soporte por atributo/clase y lista de clases con soporte 0. Las opciones `--min-test-support`, `--min-val-support` y `--min-train-support` bloquean la escritura si no se cumple la política.

El entrenamiento puede consumir directamente esos splits con `python -m training.train --manifest <manifest.csv>`: `training.dataset.create_splits_from_manifest()` arma `train`/`val`/`test` desde las filas persistidas, descarta registros no `ok`, respeta etiquetas parciales (one-hot todo-cero para el atributo desconocido) y no vuelve a muestrear ni recrear el split.

**label_captures.py** — infiere el momento del día para las imágenes de `captures/` según el timestamp del nombre del archivo:

- 06:00–18:00 → `day/`
- 18:00–21:00 → `evening/`
- 21:00–06:00 → `night (Nightvision)/` (nombre compatible con `constants.TIME_DIR_MAP`)

Los symlinks usan origen absoluto, por lo que resuelven correctamente desde `data/captures_labeled/`, y la reejecución es idempotente. Extensiones en mayúsculas (`.PNG`, `.JPG`) se parsean correctamente.

```bash
python scripts/label_captures.py
```

**capture.py (recomendado)** — captura periódica desde cámara IP usando ffmpeg con escritura atómica: escribe a temporal, decodifica/valida la imagen, y solo entonces la renombra a `capture_YYYYMMDD_HHMMSS.jpg` (UTC). Soporta `--timeout`, `--retries`, `--retry-delay`, `--interval`, `--max-captures`, cuota `--max-files`, `--retention-days` y `--camera-id`. Registra metadata JSONL en `<output-dir>/captures_metadata.jsonl` (timestamp UTC, cámara, `sha256`, dHash, dimensiones, blur, exposición, estado, intentos y error redactado). La URL de cámara se toma de `--url` o de `IP_CAMERA_URL`/`RTSP_URL` (+ `RTSP_USER`/`RTSP_PASSWORD`) y nunca se escriben credenciales en logs ni metadata.

```bash
python scripts/capture.py --camera-id valle-01 --interval 180 --max-files 500
python scripts/capture.py --url "rtsp://..." --max-captures 1
make capture
```

Cada captura fallida se reintenta y nunca deja archivo final ni temporal; el error se reporta redactado.

**capture.sh (legacy mínimo)** — wrapper shell con las mismas garantías básicas (temporal, verificación de salida y redacción en consola) para entornos que ya lo invocaban.

```bash
./scripts/capture.sh          # cada 3 minutos (default)
./scripts/capture.sh 600      # cada 10 minutos
RTSP_URL="rtsp://..." ./scripts/capture.sh
```

### Docker

```bash
make docker-build
# o manual:
docker build -t ml-climate-dentifier .
```

```bash
make docker-run
# o manual (headless por defecto):
docker run --rm \
  -e IP_CAMERA_URL="rtsp://..." \
  -e MODEL_PATH="/app/models/weather_classifier.keras" \
  -v "$PWD/models:/app/models:ro" \
  ml-climate-dentifier
```

La imagen usa `python:3.11-slim`, ejecuta como usuario no root `appuser`, arranca
en modo `--headless`, incluye `ffmpeg` y define un `HEALTHCHECK`. `.dockerignore`
excluye `.env`, datasets, modelos y artefactos para no filtrarlos al contexto de
build. El modelo y la configuración deben montarse o inyectarse por variables de
entorno; el contenedor no necesita ni incluye credenciales en la imagen.

## Configuración

### config.yaml (referencia)

| Ruta | Campo | Tipo | Default | Descripción |
|------|-------|------|---------|-------------|
| `camera.url` | string | `"${RTSP_URL}"` | URL del stream (HTTP, RTSP, MJPEG) |
| `camera.width` | int | `640` | Ancho de captura |
| `camera.height` | int | `480` | Alto de captura |
| `camera.fps` | int | `30` | FPS objetivo de captura |
| `camera.buffer_size` | int | `10` | Tamaño del buffer OpenCV |
| `camera.transport` | string | `"tcp"` | Transporte RTSP (`udp` o `tcp`) |
| `camera.reconnect_delay` | float | `1.0` | Espera inicial antes de reconectar (s) |
| `camera.max_reconnect_delay` | float | `60.0` | Espera máxima tras fallos repetidos (s) |
| `crop.enabled` | bool | `true` | Recortar el frame |
| `crop.region` | string | `"bottom_half"` | `bottom_half`: solo la mitad inferior (cámara dual-lens) |
| `model.path` | string | `"models/weather_classifier.keras"` | Ruta al modelo (placeholder: el modelo no se incluye) |
| `model.input_size` | int | `150` | Tamaño esperado por el modelo (px) |
| `model.type` | string | `"dual_head"` | Formato: `single_6class` o `dual_head` |
| `model.allow_legacy` | bool | `false` | Permitir modelos legacy sin manifest (solo migración) |
| `inference.frame_skip` | int | `5` | Predecir cada N frames |
| `inference.smoothing_window` | int | `5` | Ventana para el suavizado de probabilidades |
| `inference.confidence_threshold` | float | `0.0` | Confianza mínima (`0.0–1.0`) antes de abstenerse con `unknown` |
| `display.width` | int | `640` | Ancho de ventana de visualización |
| `display.height` | int | `480` | Alto de ventana de visualización |
| `display.font_scale` | float | `1.5` | Tamaño de fuente del overlay |
| `display.font_thickness` | int | `3` | Grosor de fuente |
| `display.color_time` | list | `[0, 255, 0]` | Color BGR del texto de tiempo |
| `display.color_weather` | list | `[0, 255, 0]` | Color BGR del texto de clima |
| `record.enabled` | bool | `false` | Grabar video a archivo |
| `record.output_path` | string | `"output.avi"` | Ruta del video de salida |
| `record.codec` | string | `"XVID"` | Códec de video |
| `record.fps` | float | `20.0` | FPS del video grabado |
| `labels.time` | list | `["Day", "Evening", "Night"]` | Nombres de clases de tiempo |
| `labels.weather` | list | `["Clear", "Cloudy", "Partly Cloudy"]` | Nombres de clases de clima |

### .env (variables de entorno)

| Variable | Descripción | Ejemplo |
|----------|-------------|---------|
| `IP_CAMERA_URL` | URL del stream (sobreescribe config.yaml). Tiene prioridad sobre `RTSP_URL` | `rtsp://192.168.1.92:554/onvif1` |
| `MODEL_PATH` | Ruta al modelo (sobreescribe config.yaml) | `models/mi_modelo.keras` |
| `RTSP_URL` | URL completa con credenciales (alternativa a `IP_CAMERA_URL`) | `rtsp://user:pass@ip:554/stream` |
| `RTSP_USER` / `RTSP_PASSWORD` | Credenciales que se insertan en `RTSP_URL` si aún no las incluye | `admin` / `pass` |

Las variables de entorno **siempre tienen prioridad** sobre `config.yaml`. Los modelos
entrenados (`.keras` + `.manifest.json`) no se incluyen en el repositorio (`models/` está
gitignored): entrena o copia uno y ajusta `MODEL_PATH` o `model.path` antes de ejecutar
`python app.py`. Los `.h5` históricos solo cargan con `model.type: single_6class` y
`model.allow_legacy: true`.

### Validación y seguridad de configuración

- `load_config()` completa valores faltantes con el `config.yaml` base y valida tipos,
  rangos y coherencia (`frame_skip >= 1`, `smoothing_window >= 1`,
  `confidence_threshold` entre `0.0` y `1.0`, transporte `tcp`/`udp`, etiquetas sin
  duplicados, etc.). Ante un error lanza `ConfigError` con el campo responsable.
- Antes de abrir la cámara, `validate_runtime_config()` exige que `camera.url` esté
  resuelta (sin placeholders `${...}`) y que `model.path` esté definido.
- Los logs de cámara redactan credenciales embebidas en la URL
  (`rtsp://usuario:clave@host/...` se muestra como `rtsp://***@host/...`).

## Tests / CI

```bash
# Ejecutar toda la suite
make test

# O directamente con pytest
python -m pytest tests/ -v

# Con cobertura
pip install pytest-cov
python -m pytest tests/ --cov=inference --cov=training
```

## Calidad / QA

```bash
# Lint estático
ruff check .

# Type checking
mypy .

# Seguridad / dead code
bandit -r training inference scripts common app.py
vulture training inference scripts common app.py

# Complejidad
radon cc training inference scripts -s
```

Tests incluidos:

| Archivo | Lo que prueba |
|---------|---------------|
| `test_config.py` | Validación de config.yaml, overrides de env, defaults y errores accionables |
| `test_security.py` | Redacción de credenciales en URLs |
| `test_preprocessing.py` | Paridad offline/vivo, conversión RGB, ROI |
| `test_manifest.py` | Creación, roundtrip y validación del manifest de modelo |
| `test_predictor.py` | Smoothing probabilístico, umbrales, abstención y reset |
| `test_dataset.py` | one-hot encoding, carga del dataset, shapes del generador |
| `test_model.py` | Arquitectura CNN/MobileNetV2, normalización, pérdida/métrica enmascaradas |
| `test_model_variants.py` | CNN GAP compacta, fine-tuning, class weights y task masking |
| `test_training_smoke.py` | Fit real, guardado/carga `.keras`, manifest y `Predictor` end-to-end |
| `test_dataset_manifest.py` | Hashes, calidad, manifest CSV, dedup, import legacy y CLI |
| `test_splits.py` | Splits determinísticos sin fuga, soporte por clase y CLI split |
| `test_capture.py` | Captura atómica, validación, timeout, reintentos, metadata y poda |
| `test_dataset_manifest_training.py` | Generadores desde splits congelados y labels parciales |
| `test_evaluate.py` | Métricas con clases ausentes, calibración, umbrales y export headless |
| `test_augmentation.py` | Augmentación determinista, rango `[0,1]`, brillo opt-in |
| `test_baselines.py` | Features, mayoría, regresión logística y labels parciales |
| `test_registry_cli.py` | Gates, promoción/rollback, model card, export y CLI end-to-end |
| `test_common.py` | Helpers compartidos (labels, iteración de imágenes, preprocesado) |
| `test_streamer.py` | Estados del stream, reconexión y redacción de logs |
| `test_visualizer.py` | Overlay dentro del frame y modo headless |
| `test_scripts.py` | build_dataset (solo analyze) y label_captures con fixtures |

Los tests no descargan pesos de ImageNet (`weights=None` en fixtures). Los
módulos nuevos (`datasets/`, `scripts/capture.py`) pasan `ruff`, `mypy` y
`bandit`; las únicas excepciones `# nosec` justifican el muestreo reproducible
de splits (no criptográfico) y la ejecución de `ffmpeg` con lista de argumentos
sin shell. CI —
GitHub Actions (`.github/workflows/ci.yml`) sobre Python 3.11, disparado en
push/PR a `main`/`master`:

- `ruff check .`.
- `mypy .`, `bandit` y `vulture`.
- Suite completa de tests (`pytest tests/ -q`) con `requirements.txt`.
- `python -m compileall` y smoke de `docker build`.

## Dataset

### Estructura actual (RAW)

| Directorio | Cantidad | Tipo de Label | Desbalance vs Clase Mayoritaria |
|------------|----------|---------------|---------------------------------|
| `day/` | 628 | Time: Day | (mayoría) |
| `evening/` | 132 | Time: Evening | 4.8x menos que Day |
| `night (Nightvision)/` | 585 | Time: Night | 1.1x menos que Day |
| `clear/` | 65 | Weather: Clear | (mayoría weather) |
| `cloudy/` | 10 | Weather: Cloudy | 6.5x menos que Clear |
| `partly_cloudy/` | 10 | Weather: Partly Cloudy | 6.5x menos que Clear |
| **Total** | **1,430** | — | — |

### Cómo se usan las etiquetas parciales

Cada imagen tiene solo **un label conocido** (time O weather, no ambos). El `DualDataGenerator` asigna:

- Para imágenes de `day/`, `evening/`, `night (Nightvision)/`: `time_label` one-hot conocido, `weather_label` desconocido, `sample_weight = [1.0, 0.0]`.
- Para imágenes de `clear/`, `cloudy/`, `partly_cloudy/`: `weather_label` one-hot conocido, `time_label` desconocido, `sample_weight = [0.0, 1.0]`.

## Modelos

| Archivo | Fecha | Clases | Tipo | Descripción |
|---------|-------|--------|------|-------------|
| `day_evening_night_classifier_20240728.h5` | 2024-07-28 | 3 (time only) | v1 single_6class | Solo clasifica momento del día |
| `day_evening_night_clear_cloudy_partly_cloudy_classifier_20240729.h5` | 2024-07-29 | 6 (time+weather) | v1 single_6class | Primer intento de clasificación conjunta |
| `day_evening_night_clear_cloudy_partly_cloudy_classifier_20240923.h5` | 2024-09-23 | 6 (time+weather) | v1 single_6class | Modelo v1 mejorado |

Los archivos `.h5` no se versionan en este repositorio (`models/` está gitignored). La tabla
describe los modelos usados durante el desarrollo; para ejecutar la inferencia debes aportar
tu propio modelo y apuntar `model.path` o `MODEL_PATH` a él.

Compatibilidad:

| Modelo | `config.yaml model.type` | Manifest | Funciona con |
|--------|--------------------------|----------|--------------|
| v1 (6 clases, softmax única) | `single_6class` | Opcional con `model.allow_legacy: true` | `app.py` |
| v2 (dual-head, 2 salidas) | `dual_head` | Requerido (`<modelo>.manifest.json`) | `app.py`, `training/` |

Para usar un modelo v2:

```yaml
model:
  path: "models/weather_classifier_20240710.keras"
  type: "dual_head"
  allow_legacy: false
```

Nota: un modelo v1 de 3 clases (solo tiempo) no es compatible con el contrato
dual-head de 6 clases esperado por `single_6class`.

## Rendimiento esperado

| Escenario | Backbone | Frame Skip | FPS Aprox | Plataforma |
|-----------|----------|------------|-----------|------------|
| Inferencia CPU | CNN | 5 | ~10-15 fps | Laptop moderna (i7, 16GB) |
| Inferencia CPU | MobileNetV2 | 5 | ~8-12 fps | Laptop moderna (i7, 16GB) |
| Inferencia GPU | CNN | 5 | ~25-30 fps | NVIDIA GTX 1660+ |
| Inferencia GPU | MobileNetV2 | 5 | ~25-30 fps | NVIDIA GTX 1660+ |
| Entrenamiento | CNN | — | ~5 min/30 epochs | NVIDIA GTX 1660 |
| Entrenamiento | MobileNetV2 | — | ~8 min/30 epochs | NVIDIA GTX 1660 |

*Nota: los FPS dependen de la cámara, red y resolución. Los tiempos de entrenamiento dependen del tamaño del dataset.*

## Roadmap

### Corto plazo

- [ ] Balancear el dataset (más imágenes evening, cloudy, partly_cloudy).
- [ ] Entrenar y publicar modelo v2 con métricas de evaluación.
- [ ] Agregar detección de lluvia (rain class).
- [ ] Dashboard web con Flask/FastAPI para mostrar histórico.

### Mediano plazo

- [ ] Interfaz web con gráficas de tendencias (evolución del clima en el tiempo).
- [ ] Almacenamiento de clasificaciones en SQLite/PostgreSQL.
- [ ] Soporte para múltiples cámaras simultáneas.
- [ ] Sistema de alertas (cambio brusco de clima, detección de eventos).

### Largo plazo

- [ ] Despliegue en edge devices (Raspberry Pi, Jetson Nano).
- [ ] Modelo de segmentación semántica para análisis más granular.
- [ ] Integración con home automation (Home Assistant, OpenHAB).
- [ ] Aplicación móvil para monitoreo remoto.

## Licencia

MIT — ver [LICENSE](LICENSE).