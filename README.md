# 🎫 Clasificación Inteligente de Prioridad de Tickets

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.0+-orange.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.5+-green.svg)](https://xgboost.readthedocs.io/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Sistema de Machine Learning para la clasificación automática de prioridad de tickets de soporte TI, optimizado para maximizar la detección de casos **Urgentes** y apoyar decisiones operativas.

## 📋 Tabla de Contenidos

- [Descripción](#-descripción)
- [Problemática](#-problemática)
- [Dataset](#-dataset)
- [Metodología](#-metodología)
- [Modelos Implementados](#-modelos-implementados)
- [Resultados](#-resultados)
- [Instalación](#-instalación)
- [Uso](#-uso)
- [Estructura del Proyecto](#-estructura-del-proyecto)
- [Conclusiones](#-conclusiones)
- [Recomendaciones](#-recomendaciones)

## 📖 Descripción

Este proyecto desarrolla un clasificador de prioridad de tickets (**Baja**, **Media**, **Urgente**) para maximizar la detección de casos Urgentes y apoyar decisiones operativas en soporte TI. 

Se construye un pipeline completo que incluye:
- ✅ Carga y análisis exploratorio de datos
- ✅ Etiquetado "silver" con reglas interpretables
- ✅ Ingeniería de características (texto + metadatos)
- ✅ Data Augmentation con tickets sintéticos
- ✅ Entrenamiento de múltiples modelos
- ✅ Evaluación con métricas centradas en "Urgente"
- ✅ Sistema de inferencia con umbrales ajustados

## ⚠️ Problemática

En organizaciones con alto volumen de tickets, identificar rápidamente los casos realmente urgentes impacta directamente:

| Problema | Impacto |
|----------|---------|
| Priorización inconsistente | Textos ambiguos y metadatos incompletos |
| Falsas negativas en "Urgente" | Impacto en operaciones y SLA |
| Falta de interpretabilidad | Decisiones difíciles de justificar |

### Criterios de Éxito
- 📈 Aumentar el **Recall de "Urgente"**
- ⚖️ Mantener **Balanced Accuracy** aceptable
- 🔍 Proveer explicaciones claras de las predicciones

## 📊 Dataset

**Fuente:** Export de tickets corporativos con campos relevantes.

### Campos Utilizados
| Campo | Descripción |
|-------|-------------|
| `Asunto` | Título del ticket |
| `Descripción` | Detalle del problema |
| `Solicitante VIP` | Indicador de cliente VIP |
| `Estado de resolución` | Within SLA / SLA Violated |
| `Categoría` | Tipo de ticket (SAP, Internet, etc.) |
| `Origen` | Canal de entrada (Portal, Teléfono) |
| `Hora de creación` | Timestamp del ticket |
| `Prioridad` | Prioridad original asignada |

### Data Augmentation
Se generan **150 tickets urgentes sintéticos** basados en plantillas realistas para mejorar el balance de clases:
- Servidores y sistemas caídos
- Problemas de red/internet
- Producción parada
- Casos VIP críticos
- Problemas de seguridad

## 🔧 Metodología

### 1. Etiquetado Silver Standard
Sistema de reglas lingüísticas y de negocio:

```python
# Keywords de urgencia alta
KEYWORDS_URGENCIA_ALTA = [
    'urgente', 'crítico', 'caído', 'caida', 'parada', 
    'emergencia', 'inoperativo', 'bloqueado'
]

# Reglas de clasificación
- VIP + problema → Urgente
- SLA Violated → Urgente  
- Teléfono + problema → Urgente
- Gritos (>25% mayúsculas) + problema → Urgente
```

### 2. Ingeniería de Features

| Tipo | Features |
|------|----------|
| **Texto** | TF-IDF (500 features, n-grams 1-2) |
| **NLP** | Exclamaciones, mayúsculas, keywords, score_urgencia |
| **Temporal** | Hora, día semana, fuera de horario, fin de semana |
| **Metadatos** | VIP, origen teléfono, categoría, sistema crítico |

### 3. Balanceo de Clases
- **SMOTE** para oversampling de clase minoritaria
- **Class weights** en modelos que lo soportan

## 🤖 Modelos Implementados

| Modelo | Descripción |
|--------|-------------|
| **Decision Tree** | Árbol de decisión con profundidad limitada |
| **Random Forest** | Ensemble de 300 árboles |
| **SVM** | Support Vector Machine con kernel RBF |
| **Neural Network** | MLP con capas (128, 64, 32) |
| **XGBoost** | Gradient Boosting optimizado |
| **LightGBM** | Gradient Boosting eficiente |
| **Gradient Boosting** | Implementación sklearn |

## 📈 Resultados

### Métricas Comparativas

Los modelos se evalúan con énfasis en:
- **Recall Urgente**: Capacidad de detectar todos los casos urgentes
- **Balanced Accuracy**: Balance entre todas las clases
- **F1 Urgente**: Armonía entre precisión y recall para urgentes
- **AUROC**: Área bajo la curva ROC

### Modelo Seleccionado: XGBoost

**Justificación:**
- ✅ Métricas comparables a Random Forest
- ✅ Mejor generalización mediante gradient boosting
- ✅ Manejo nativo de clases desbalanceadas (`scale_pos_weight`)
- ✅ Mayor robustez y menor riesgo de overfitting
- ✅ Ampliamente usado en producción

### Sistema de Umbral Ajustado

Para favorecer la detección de urgentes:
```python
UMBRAL_URGENTE = 0.20  # (normal sería ~0.33)
UMBRAL_MEDIA = 0.35
```

Este ajuste **incrementa el Recall de Urgentes** con impacto controlado en el balance general.

## 💻 Instalación

### Requisitos
```bash
Python >= 3.8
```

### Dependencias
```bash
pip install numpy pandas matplotlib seaborn scikit-learn imbalanced-learn xgboost lightgbm
```

### Instalación Completa
```bash
# Clonar repositorio
git clone https://github.com/usuario/clasificacion-prioridad-tickets.git
cd clasificacion-prioridad-tickets

# Crear entorno virtual
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Instalar dependencias
pip install -r requirements.txt
```

## 🚀 Uso

### Ejecutar Notebook
```bash
jupyter notebook Clasificacion_Prioridad_Inteligente.ipynb
```

### Ejemplo de Inferencia
```python
# Predecir prioridad de un nuevo ticket
sugerir_prioridad_v2(
    asunto="URGENTE SERVIDOR CAIDO!!!", 
    descripcion="El servidor de SAP no responde y producción está parada", 
    categoria="SAP", 
    origen="Teléfono", 
    es_vip=True
)
# Output: URGENTE (con probabilidades y score de urgencia)
```

## 📁 Estructura del Proyecto

```
PROYECTO FINAL/
│
├── 📓 Clasificacion_Prioridad_Inteligente.ipynb  # Notebook principal
├── 📄 README.md   
└── 🖼️ comparacion_modelos.png                   # Visualización de resultados
```

## 🎯 Conclusiones

1. **Enfoque híbrido efectivo**: La combinación de reglas lingüísticas + ML mejora la detección de urgentes manteniendo interpretabilidad.

2. **Features clave identificadas**: Las señales de urgencia (keywords, exclamaciones, mayúsculas) y metadatos (VIP, teléfono) son determinantes.

3. **Umbral ajustable**: El ajuste del umbral de decisión permite calibrar el trade-off entre recall y precisión según necesidades operativas.

4. **Pipeline reproducible**: El sistema es extensible y apto para mejora continua y despliegue en producción.

## 💡 Recomendaciones

| Área | Acción |
|------|--------|
| **Datos** | Recolectar y etiquetar más ejemplos de urgentes reales |
| **Modelo** | Explorar tuning de hiperparámetros con validación cruzada |
| **Umbrales** | Ajustar dinámicamente por horario/origen |
| **Monitoreo** | Implementar tracking de Recall Urgente y SLA en producción |
| **Feedback** | Flujo de revisión de falsas negativas para mejora continua |

## 📝 Licencia

Este proyecto está bajo la Licencia MIT - ver el archivo [LICENSE](LICENSE) para más detalles.

## 👥 Autores

- **José Luis** - *Desarrollo inicial* - Maestría en Machine Learning

---

<p align="center">
  <i>Proyecto Final - Ciclo I - Machine Learning</i>
</p>
