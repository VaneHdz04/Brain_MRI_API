# 🧠 Brain MRI API: Plataforma de Detección y Segmentación de Tumores Cerebrales

**Brain MRI API** es una plataforma web desarrollada con **Django** y potenciada por **TensorFlow** para el entrenamiento, evaluación y comparación de modelos de **Deep Learning** aplicados al análisis de imágenes de resonancia magnética cerebral (MRI).

El sistema integra arquitecturas **AlexNet** y **ResUNet**, permitiendo detectar y segmentar tumores cerebrales mediante aprendizaje automático y visualización avanzada de resultados.

---

## 🎯 Objetivo del Proyecto

El propósito principal de **Brain MRI API** es ofrecer una herramienta integral para el diagnóstico asistido por IA, combinando modelos de clasificación y segmentación de imágenes médicas.  
A través de una interfaz web moderna e interactiva, los usuarios pueden **entrenar modelos**, **visualizar métricas** y **comparar su desempeño** en tiempo real.

---

## 🧱 Características Principales

- 🧩 **Entrenamiento de modelos AlexNet y ResUNet** desde la interfaz web.
- 🧠 **Clasificación y segmentación automática** de imágenes de resonancia magnética cerebral.
- 📊 **Visualización de métricas**: accuracy, pérdida y matrices de confusión.
- 🧾 **Reportes visuales automáticos** generados con Matplotlib y Seaborn.
- 💾 **Persistencia de modelos y resultados** en MongoDB o SQLite.
- 🌐 **Interfaz moderna y responsiva** desarrollada con **TailwindCSS**.
- ⚙️ **Arquitectura modular Django**, fácil de extender y mantener.

---

## 🧠 Tecnologías Implementadas

| Área | Tecnología | Descripción |
|------|-------------|-------------|
| **Backend** | Django | Framework principal del proyecto |
| **Base de Datos** | MongoDB / SQLite | Almacenamiento flexible para configuraciones y resultados |
| **Deep Learning** | TensorFlow / Keras | Entrenamiento de modelos AlexNet y ResUNet |
| **Procesamiento de Imágenes** | OpenCV / Scikit-Image | Preprocesamiento y manipulación de imágenes MRI |
| **Visualización** | Matplotlib / Seaborn | Gráficas de precisión, pérdida y comparaciones |
| **Frontend** | TailwindCSS + HTML | Interfaz dinámica, limpia y moderna |
| **Control de Versiones** | Git / GitHub | Gestión del código fuente y colaboración |

---

## ⚙️ Requisitos Previos

Antes de ejecutar la aplicación, asegúrate de tener instalado:

- 🐍 **Python 3.8+**
- 📦 **pip** (Administrador de paquetes de Python)
- 🧰 **TensorFlow 2.x**
- 🧭 **MongoDB** o base SQLite local
- 🎨 **Virtualenv o Conda** (recomendado)

---

## 🚀 Instalación y Ejecución

### 1️⃣ Clonar el repositorio

```bash
git clone https://github.com/tu_usuario/brain_api.git
cd brain_api

```

### 2️⃣ Crear y activar entorno virtual

```bash
python -m venv venv
source venv/bin/activate     # macOS / Linux
venv\Scripts\activate        # Windows
```
### 3️⃣ Instalar dependencias
```bash
pip install -r requirements.txt
```
### 4️⃣ Ejecutar el servidor de desarrollo
```bash
python manage.py runserver 0.0.0.0:8000
```
### 5️⃣ Abrir en el navegador
```bash

👉 http://localhost:8000
```
### 🧪 Flujo de Uso

- Accede a la interfaz principal en el navegador.

- Haz clic en “🚀 Entrenar Modelos”.

- El sistema cargará los datos MRI desde data_mask.csv y entrenará los modelos:

- AlexNet: Clasificación (tumor / no tumor)

- ResUNet: Segmentación (localización del tumor)

- Al finalizar, se mostrarán:

    📈 Gráficas de pérdida y precisión.

    🔍 Matriz de confusión.

    🧩 Comparación visual de máscaras reales y predichas.

- Los resultados se almacenan automáticamente en /models_api/static/plots/.



### 📂 Estructura del Proyecto
```
BRAIN_API/
├── brain_api/
│   ├── settings.py           # Configuración principal de Django
│   ├── urls.py               # Enrutamiento global
│   ├── wsgi.py / asgi.py     # Entradas del servidor
│
├── models_api/
│   ├── brain_models.py       # Entrenamiento y comparación AlexNet + ResUNet
│   ├── utilities.py          # Funciones auxiliares (DataGenerator, pérdidas personalizadas)
│   ├── views.py              # Lógica de endpoints y respuestas JSON
│   ├── templates/
│   │   └── index.html        # Interfaz principal con Tailwind
│   └── static/
│       └── plots/            # Imágenes generadas por los modelos
│
├── db.sqlite3                # Base de datos local
├── manage.py                 # Comando principal de Django
└── README.md                 # Documentación del proyecto

```
### 📊 Resultados Visuales

El sistema genera automáticamente las siguientes gráficas en models_api/static/plots/:

- alexnet_accuracy_plot.png

- alexnet_loss_plot.png

- alexnet_confusion_matrix.png

- resunet_accuracy_plot.png

- resunet_loss_plot.png

- resunet_comparacion_visual.png

Estas gráficas se integran en la interfaz HTML para una comparación visual directa entre ambos modelos.

### 🔬 Modelos Implementados
🧩 AlexNet

- Modelo clásico de clasificación de imágenes.

- Determina si una resonancia presenta un tumor o no.

- Utiliza capas convolucionales, batch normalization y dropout.

- Entrenado con categorical_crossentropy y optimizador Adam.

### 🧠 ResUNet

- Modelo avanzado de segmentación médica.

- Basado en la arquitectura UNet con bloques residuales.

- Identifica y localiza regiones tumorales.

- Emplea la función de pérdida Focal Tversky Loss para mejorar la precisión en áreas pequeñas.

### 💾 Salida Esperada

Tras el entrenamiento, se muestran métricas clave en pantalla:

```
| Métrica             | Descripción                                          |
|---------------------|------------------------------------------------------|
| AlexNet Accuracy    | Precisión del clasificador (tumor/no tumor)          |
| ResUNet Accuracy    | Precisión de segmentación del tumor                  |
| Visualizaciones     | Gráficas de pérdida, precisión y comparación visual  |
```

### 🔐 Buenas Prácticas y Recomendaciones

- Ejecuta el entrenamiento con GPU si está disponible (CUDA o cuDNN).

- Mantén tus datasets organizados y actualizados.

- Evita cerrar el servidor durante el entrenamiento.

- Usa entornos virtuales para aislar dependencias.

- Los modelos guardados (.h5) pueden reutilizarse para evaluación sin reentrenamiento.

### 👩‍💻 Autora

Desarrollado por: Vanesa Hernández Martínez
Proyecto: Análisis de Resonancias Cerebrales con Deep Learning (AlexNet & ResUNet)
Año: 2025
Tecnologías: Django · TensorFlow · TailwindCSS · OpenCV
