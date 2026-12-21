# Killa — Detección de baches en Abancay con YOLO26s

Proyecto de investigación de la Universidad Nacional Micaela Bastidas de Apurímac (UNAMBA) que evalúa la capacidad de generalización de YOLO26s para detectar baches en fotografías de vías urbanas de Abancay, Perú.

El propósito es determinar cómo influye la procedencia de las imágenes de entrenamiento en el desempeño del detector y qué aporta la incorporación de fotografías locales. El modelo identifica una única clase (`bache`) y devuelve cajas delimitadoras con su nivel de confianza, lo que puede servir de apoyo a la inspección vial.

## Objetivos

- Comparar cuatro modelos YOLO26s entrenados mediante aprendizaje por transferencia con diferentes fuentes de datos.
- Evaluar su desempeño sobre un mismo conjunto de fotografías de Abancay, reservado para la prueba final.
- Analizar la precisión, las omisiones y las falsas detecciones de cada configuración.

## Conjuntos de datos

| Fuente | Descripción |
| --- | --- |
| [Baches-Carreteras](https://huggingface.co/datasets/Duranishhh/baches-carreteras) | Colección externa de 4 719 fotografías de carreteras antes de la depuración. |
| [HRP4K](https://doi.org/10.5281/zenodo.21941931) | Fotografías de alta resolución tomadas desde un vehículo en China. Se utilizaron los 4 086 pares de imágenes y etiquetas disponibles en la copia del proyecto. |
| [Abancay](data/abancay.yolo26/) | Colección propia de 176 fotografías de vías urbanas tomadas en noviembre de 2026, con anotaciones revisadas manualmente en Roboflow. |

Las anotaciones utilizan el formato YOLO, con un archivo de texto por imagen que contiene la clase, el centro, el ancho y el alto normalizados de cada caja.

La colección local se divide por secuencias de captura para reducir el riesgo de que fotografías muy similares aparezcan en diferentes particiones. Los cuatro modelos se evalúan con las mismas 88 fotografías de prueba, que contienen 160 anotaciones de baches.

### Particiones del experimento

| Configuración | Entrenamiento (imágenes) | Validación (imágenes) | Prueba común (imágenes) |
| --- | ---: | ---: | ---: |
| Baches-Carreteras | 3 269 | 720 | 88 |
| HRP4K | 2 286 | 900 | 88 |
| Abancay local | 70 | 18 | 88 |
| Combinado | 5 625 | 1 638 | 88 |

## Metodología

1. Realizar un análisis exploratorio de las imágenes, resoluciones, condiciones de iluminación y distribución de las cajas anotadas.
2. Comprobar las anotaciones, identificar duplicados y preparar las particiones de entrenamiento, validación y prueba.
3. Ajustar cuatro detectores a partir de los mismos pesos `yolo26s.pt` preentrenados en COCO, con imágenes de entrada de 640 × 640 píxeles, 50 épocas, una paciencia de 15 épocas y semilla 42.
4. Seleccionar los mejores pesos (`best.pt`) según la mAP50–95 de validación y evaluar los modelos sobre la prueba común.
5. Comparar las métricas, curvas de precisión y sensibilidad, matrices de confusión y ejemplos visuales de detección.

El ajuste local utiliza SGD y lotes de 16 imágenes. Los otros tres ajustes utilizan AdamW y lotes de 32 imágenes. El entrenamiento registrado se ejecutó en una NVIDIA GeForce RTX 4060 Laptop con PyTorch, CUDA y Ultralytics.

## Resultados

Resultados del estudio en las 88 fotografías reservadas de Abancay, expresados en porcentajes.

| Modelo | mAP50–95 | mAP50 | Precisión | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baches-Carreteras | 22,31 | 45,31 | 57,02 | 40,63 | 47,45 |
| HRP4K | 4,79 | 11,36 | 15,38 | 20,00 | 17,39 |
| Abancay local | 28,38 | 53,79 | **63,00** | 39,38 | 48,46 |
| Combinado | **30,59** | **58,89** | 57,23 | **61,88** | **59,46** |

La mAP50–95 mide la precisión media de detección para diez umbrales de solapamiento (IoU) entre 0,50 y 0,95. La precisión, el recall y F1 de la tabla se calcularon con un umbral de confianza de 0,25 e IoU de 0,50.

El modelo combinado obtuvo la mayor mAP50–95 y detectó 99 de los 160 baches anotados, con 74 falsas detecciones. El modelo local obtuvo la mayor precisión y produjo 37 falsas detecciones, aunque omitió más instancias. Los resultados muestran el aporte de las imágenes de la propia ciudad y el beneficio de combinar fuentes para recuperar más baches.

Todas las fotografías locales contienen baches. Esta característica limita la evaluación de falsas alertas durante recorridos urbanos completos. Además, el resultado de HRP4K corresponde al subconjunto disponible en el proyecto.

## Estructura del proyecto

| Archivo o carpeta | Contenido |
| --- | --- |
| [Killa_Abancay_Local.ipynb](Killa_Abancay_Local.ipynb) | Entrenamiento y evaluación con datos locales. |
| [Killa_BachesCarreteras.ipynb](Killa_BachesCarreteras.ipynb) | Experimento con Baches-Carreteras. |
| [Killa_HRP4K.ipynb](Killa_HRP4K.ipynb) | Experimento con HRP4K. |
| [Killa_Combinado.ipynb](Killa_Combinado.ipynb) | Experimento con las tres fuentes combinadas. |
| [Killa_Abancay.ipynb](Killa_Abancay.ipynb) | Exploración y comparación de configuraciones anteriores. |
| [killaYL.ipynb](killaYL.ipynb) | Desarrollo y entrenamiento inicial de KillaV1. |
| [pruebas-killa.ipynb](pruebas-killa.ipynb) | Pruebas de inferencia de KillaV1 sobre imágenes y videos. |
| `data/` | Colecciones de fotografías y etiquetas. |
| `artifacts/` | Pesos entrenados, datos procesados, métricas y gráficos generados. |
| [paper/](paper/) | Manuscrito científico, figuras y material suplementario. |
| [presentation/](presentation/) | Diapositivas de la investigación. |
| [requirements.txt](requirements.txt) | Dependencias del entorno de Python. |

## Instalación y ejecución

### Requisitos

- Python 3.12 (se utilizó la versión 3.12.10).
- GPU NVIDIA compatible con CUDA 12.6 para la configuración registrada de entrenamiento y evaluación.
- Un editor con soporte para notebooks Jupyter, como Visual Studio Code.

Desde la raíz del proyecto, ejecuta los siguientes comandos en PowerShell para crear el entorno e instalar las dependencias.

```powershell
py -3.12 -m venv env
.\env\Scripts\python.exe -m pip install -r requirements.txt
.\env\Scripts\python.exe -m ipykernel install --user --name killa --display-name "Python (Killa)"
```

### Reproducir los experimentos

1. Conserva las fotografías y etiquetas locales incluidas en `data/abancay.yolo26/test/`. Esta carpeta contiene la colección completa de 176 imágenes y los notebooks realizan la división por secuencias.
2. Para los experimentos externos, descarga las colecciones desde las fuentes indicadas y organiza Baches-Carreteras en `data/baches-carreteras/` (imágenes en `train`, `validation` y `test`, etiquetas en `etiquetas_yolo/` con las mismas divisiones). Organiza HRP4K en `data/HRP4K/` (divisiones `train`, `valid` y `test`, cada una con `images` y `labels`).
3. Abre uno de los cuatro notebooks experimentales desde la raíz del proyecto y selecciona el kernel **Python (Killa)**.
4. Configura `ENTRENAR = True` y `EVALUAR = True` para realizar el entrenamiento y la evaluación. Ejecuta las celdas en orden. Si ya existen resultados de entrenamiento, archívalos antes de repetir el ajuste o utiliza `ENTRENAR = False` para conservar y evaluar los pesos existentes.
5. Consulta los resultados generados en `artifacts/abancay_local/`, `artifacts/baches_carreteras/`, `artifacts/hrp4k/` o `artifacts/combinado/`, según el experimento.

Los pesos y artefactos generados, así como las colecciones externas, se excluyen del control de versiones. Para reproducir exactamente el estudio se necesita el mismo subconjunto de HRP4K utilizado durante la investigación.

## Documentación de la investigación

- [Artículo científico en PDF](paper/sn-article.pdf).
- [Código fuente del artículo en LaTeX](paper/sn-article.tex).
- [Material suplementario](paper/Material_suplementario.zip), con configuraciones, historiales, curvas y conteos de evaluación.
- [Presentación del proyecto](presentation/presentation.pdf).

## Autores

- Richard Valentin Arenaza Ccaccya
- Yerymay Rayme Pimentel

Escuela Académico Profesional de Ingeniería Informática y Sistemas, Facultad de Ingeniería, Universidad Nacional Micaela Bastidas de Apurímac (UNAMBA), Abancay, Perú.
