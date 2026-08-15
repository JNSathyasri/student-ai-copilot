# Student AI Copilot

An AI-powered academic advisor that combines machine learning, explainable AI, retrieval-augmented generation, and personalized recommendations to help students understand and improve their academic performance.

## Overview

**Student AI Copilot** is an intelligent academic assistance system designed to analyze student performance and provide personalized academic guidance.

The system combines predictive machine learning models with Generative AI, Retrieval-Augmented Generation (RAG), explainable AI, and recommendation components to support students across different academic and career-related dimensions.

### The system provides

- Academic performance prediction
- Burnout risk assessment
- Placement readiness analysis
- Personalized study planning
- Explainable AI-based predictions
- RAG-based academic assistance
- AI-powered recommendations
- Academic report generation
- Interactive student analysis

---

## Key Features

### 📊 Academic Performance Prediction

Uses machine learning models to analyze student-related features and predict academic performance.

### 🧠 Burnout Risk Analysis

Analyzes academic and behavioral indicators to estimate burnout risk and provide personalized guidance.

### 💼 Placement Readiness

Evaluates relevant student factors to provide an indication of placement readiness and identify areas that may require improvement.

### 🔍 Explainable AI

Uses SHAP-based explainability to identify the factors influencing model predictions.

Instead of treating predictions as black-box outputs, the system provides insights into **why** a particular prediction was made.

### 📚 Retrieval-Augmented Generation

The academic AI assistant uses Retrieval-Augmented Generation (RAG) to ground responses using a curated academic knowledge base.

The knowledge base contains resources covering:

- Academic regulations
- Study strategies
- Learning science
- Time management
- Exam preparation
- Placement preparation
- Career roadmaps
- Programming learning
- Productivity
- Burnout prevention

### 📅 Personalized Study Planning

Generates personalized study recommendations based on student analysis and identified areas for improvement.

### 💬 AI Academic Assistant

Integrates a Large Language Model to provide context-aware academic assistance and recommendations.

### 📄 Academic Report Generation

Generates structured academic reports based on student analysis and prediction results.

### 🖥️ Interactive Dashboard

Provides a Streamlit-based interface for entering student information, viewing predictions, interacting with the AI assistant, and performing analysis.

---

## System Architecture

The overall architecture of the Student AI Copilot is shown below.

![System Architecture](docs/architecture.jpg)

> **Note:** Place your architecture image at `docs/architecture.jpg` in the repository.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend / UI | Streamlit |
| Machine Learning | Scikit-learn |
| Explainable AI | SHAP |
| Generative AI | Google Gemini API |
| RAG | Retrieval-Augmented Generation |
| Embeddings | Sentence Transformers |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib |
| Report Generation | ReportLab |
| Model Persistence | Joblib |
| Configuration | Python-dotenv |
| Testing | Python |

---

## Machine Learning Pipeline

The machine learning workflow follows a structured pipeline:

```text
Data Loading
     ↓
Data Preprocessing
     ↓
Feature Engineering
     ↓
Model Training
     ↓
Model Evaluation
     ↓
Prediction
     ↓
Explainability
     ↓
Recommendations
```

The project includes separate components for data loading, preprocessing, feature engineering, model training, prediction, burnout analysis, placement analysis, and explainability.

Model comparison results are maintained in:

```text
model_comparison.csv
```

---

## Explainable AI

The project incorporates **SHAP (SHapley Additive exPlanations)** to improve the interpretability of machine learning predictions.

The explainability layer helps identify which features contribute to a prediction and provides a more transparent view of the model's decision-making process.

This allows the system to move beyond:

> "Your predicted outcome is X."

toward:

> "These factors contributed most to the prediction."

---

## RAG Pipeline

The academic assistance component uses a Retrieval-Augmented Generation pipeline.

```text
User Question
      ↓
Query Processing
      ↓
Embedding Generation
      ↓
Knowledge Retrieval
      ↓
Relevant Context
      ↓
Prompt Construction
      ↓
LLM
      ↓
Grounded Response
```

The system retrieves relevant information from the local academic knowledge base before generating the final response.

This approach helps provide responses grounded in the project's curated academic resources.

---

## Knowledge Base

The repository contains a structured academic knowledge base under:

```text
docs/knowledge/
```

Current knowledge areas include:

```text
academic_regulations.md
burnout_prevention.md
career_roadmaps.md
exam_preparation.md
learning_science.md
placement_preparation.md
productivity.md
programming_learning.md
study_strategies.md
time_management.md
```

These resources provide contextual information for the RAG-based academic assistant.

---

## Personalized Recommendations

The system combines prediction results, explainability insights, and retrieved academic knowledge to generate personalized recommendations.

Examples include:

- Study planning
- Academic improvement strategies
- Placement preparation
- Learning recommendations
- Productivity guidance
- Burnout-related recommendations

---

## Project Structure

```text
student-ai-copilot/
│
├── app.py
├── requirements.txt
├── model_comparison.csv
├── .env.example
├── .gitignore
│
├── config/
│   ├── config.py
│   ├── logger.py
│   └── __init__.py
│
├── docs/
│   └── knowledge/
│       ├── academic_regulations.md
│       ├── burnout_prevention.md
│       ├── career_roadmaps.md
│       ├── exam_preparation.md
│       ├── learning_science.md
│       ├── placement_preparation.md
│       ├── productivity.md
│       ├── programming_learning.md
│       ├── study_strategies.md
│       └── time_management.md
│
├── src/
│   ├── ai_engine.py
│   ├── burnout.py
│   ├── burnout_model.py
│   ├── dashboard.py
│   ├── data_loader.py
│   ├── embeddings.py
│   ├── feature_engineering.py
│   ├── knowledge_generator.py
│   ├── llm_client.py
│   ├── placement.py
│   ├── predictor.py
│   ├── preprocessing.py
│   ├── prompts.py
│   ├── rag_pipeline.py
│   ├── report_generator.py
│   ├── shap_explainer.py
│   ├── study_plan.py
│   ├── train.py
│   ├── trainer.py
│   ├── utils.py
│   ├── visualization.py
│   │
│   └── ui/
│       ├── home.py
│       ├── student_form.py
│       ├── ai_chat_tab.py
│       ├── batch_analysis.py
│       ├── sidebar.py
│       └── about.py
│
└── test_report.py
```

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/JNSathyasri/student-ai-copilot.git
cd student-ai-copilot
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

#### Windows

```bash
venv\Scripts\activate
```

#### Linux / macOS

```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Configuration

Create a `.env` file using the provided example:

### Windows

```bash
copy .env.example .env
```

### Linux / macOS

```bash
cp .env.example .env
```

Add the required API credentials to `.env`.

**Never commit `.env` or API keys to GitHub.**

The repository intentionally provides `.env.example` as a configuration template without exposing secret credentials.

---

## Running the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

The application will then be available through the local Streamlit server.

---

## Model Artifacts

Trained model binaries and generated runtime artifacts are intentionally excluded from the repository.

The `.gitignore` configuration excludes:

- Virtual environments
- Environment variables
- Model binaries
- Vector databases
- Logs
- Generated reports
- Build artifacts
- Python caches

This keeps the repository lightweight and prevents accidental exposure of credentials or generated files.

---

## Results

Model comparison results are maintained in:

```text
model_comparison.csv
```

The project evaluates different machine learning approaches as part of its model development workflow.

Detailed model performance should be interpreted together with the dataset, preprocessing pipeline, and evaluation methodology.

---

## Project Goals

The goal of Student AI Copilot is to explore how **Machine Learning and Generative AI can work together in an academic decision-support system**.

Rather than relying on an LLM alone, the system combines:

**Prediction + Explainability + Retrieval + Recommendations + Generative AI**

to provide more structured and personalized academic assistance.

---

## Current Status

The project currently includes:

- Machine learning pipeline
- Academic performance prediction
- Burnout analysis
- Placement analysis
- Feature engineering
- SHAP-based explainability
- RAG pipeline
- Academic knowledge base
- Gemini LLM integration
- Personalized study planning
- Streamlit interface
- Academic report generation
- Model comparison

Future development can focus on improving model robustness, evaluation, user experience, deployment, and production readiness.

---

## Future Improvements

Potential future improvements include:

- Improved model validation and generalization
- Expanded academic datasets
- Enhanced RAG retrieval quality
- More advanced recommendation strategies
- Improved explainability visualizations
- Production deployment
- Authentication and user management
- Persistent student profiles
- Automated monitoring and evaluation
- Expanded academic and career knowledge base

---

## Author

### J N Sathyasri

**M.Tech Computer Science Engineering**

Interested in:

**Software Development • AI/ML • Generative AI • RAG • MLOps • Data Science • Backend Engineering**

GitHub: [JNSathyasri](https://github.com/JNSathyasri)

LinkedIn: [J N Sathyasri](https://www.linkedin.com/in/j-n-sathyasri-36250b220/)