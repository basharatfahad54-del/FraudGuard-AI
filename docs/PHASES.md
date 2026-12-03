# FraudGuard AI — Development Phases for OpenCode

**Project:** FraudGuard AI – Intelligent Credit Card Fraud Detection System  
**Purpose:** Step-by-step implementation plan for OpenCode AI  
**Frontend:** React + Vite  
**Backend:** Python + FastAPI  
**Machine learning:** scikit-learn + XGBoost  
**Deployment target:** Free-tier hosting where practical
**Github URL:** https://github.com/basharatfahad54-del/FraudGuard-AI

---

## Instructions for OpenCode AI

Act as a senior machine-learning engineer, Python backend engineer, React frontend engineer, QA engineer and technical writer.

Build **one complete project only**: FraudGuard AI, a credit card fraud detection system. Follow the phases in this document in order. Do not skip ahead or mark a phase complete until its acceptance criteria pass.

### Mandatory working rules

1. **Inspect before changing:** First inspect the existing repository, files, installed tools and project state. Preserve useful existing work.
2. **Work phase by phase:** Implement only the current phase, run its checks, summarize changed files and results, then proceed to the next phase.
3. **Do not fabricate results:** Never invent dataset statistics, model scores, test results, screenshots, deployment URLs or completed features. Generate them from actual runs.
4. **Keep ML work genuine:** Train models using the supplied dataset. Do not hardcode predictions or create fake model metrics.
5. **Prevent data leakage:** Fit all learned preprocessing and feature-selection steps on training data only. Any resampling must happen only inside training folds.
6. **Use reproducible experiments:** Set and document random seeds where applicable. Record package versions, split strategy and evaluation configuration.
7. **Keep the test set untouched:** Do not use final test data for feature selection, tuning, threshold selection or model decisions.
8. **Use one consistent inference pipeline:** The exact fitted preprocessing and model pipeline used during evaluation must be saved and loaded by the backend.
9. **Validate all inputs:** Validate API payloads on the backend and form inputs on the frontend. Never trust frontend validation alone.
10. **Protect secrets and data:** Do not commit `.env` files, API keys, private data or unnecessary large artifacts. Do not upload real cardholder information.
11. **Document commands:** Every phase must update setup/run instructions when commands or configuration change.
12. **Ask only when blocked:** If a required decision or resource is missing (for example, dataset path or instructor approval), explain exactly what is needed. Do not silently invent it.

### Project-wide constraints

- The target column is `Class`: `0` = legitimate, `1` = fraudulent.
- The expected CSV filename is `creditcard.csv`, but verify the actual file and schema.
- The commonly distributed dataset has `Time`, `Amount`, `V1`–`V28`, and `Class`; verify all columns rather than assuming.
- Required algorithms:
  1. Logistic Regression
  2. Decision Tree Classifier
  3. Random Forest Classifier
  4. Support Vector Machine (SVM)
  5. XGBoost Classifier
- Required feature-selection approaches: at least three distinct techniques, such as a filter method, wrapper method and embedded method.
- Required evaluation: precision, recall, F1-score, ROC-AUC, PR-AUC / average precision and confusion matrix. Accuracy may be reported but must not be the sole selection metric.
- Frontend must use **React + Vite**. Do not replace it with Streamlit.
- Backend must expose a documented API. Prefer FastAPI and Pydantic.
- This is an academic prototype, not a production banking or payment authorization system.

---

## Phase 0 — Repository Inspection and Project Setup

### Goal
Understand the workspace and create a clean, maintainable project structure before implementation.

### Tasks
- Inspect the current repository and identify existing files, code, environment and Git status.
- Check Python, Node.js and npm versions.
- Confirm whether the approved dataset is present. If not, request that the user place `creditcard.csv` in the documented data directory.
- Confirm the dataset license/usage terms and instructor approval; do not claim approval.
- Create a project structure similar to:

```text
fraudguard-ai/
├── backend/
│   ├── app/
│   │   ├── api/
│   │   ├── core/
│   │   ├── schemas/
│   │   └── services/
│   ├── ml/
│   │   ├── data/
│   │   ├── features/
│   │   ├── training/
│   │   └── evaluation/
│   ├── artifacts/
│   ├── tests/
│   ├── requirements.txt
│   └── README.md
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── pages/
│   │   ├── services/
│   │   ├── hooks/
│   │   ├── types/
│   │   └── styles/
│   ├── package.json
│   └── README.md
├── data/
│   └── README.md
├── reports/
│   ├── figures/
│   └── results/
├── docs/
│   ├── MVP.md
│   └── PHASES.md
├── .gitignore
└── README.md
```

- Keep raw data out of Git unless the user explicitly chooses otherwise after checking licensing and repository size.
- Add `.gitignore` entries for virtual environments, `node_modules`, `.env`, caches, logs and generated files that should not be committed.
- Create Python virtual environment instructions and frontend installation instructions.
- Add a root README with project overview and current status.

### Deliverables
- Repository structure.
- `.gitignore`.
- Backend and frontend starter configuration.
- Data placement instructions.
- Initial root README.

### Acceptance criteria
- Python and Node/npm versions are recorded.
- Backend and frontend dependencies can be installed.
- No secrets or raw dataset are accidentally committed.
- The project structure is understandable and documented.

---

## Phase 1 — Build and Validate the Machine-Learning Model

### Goal
Complete the core machine-learning work first. Produce a reproducible, evaluated and saved model pipeline before building the user interface.

### 1.1 Dataset inspection
- Load the actual `creditcard.csv` using Pandas.
- Verify row count, column count, column names and data types.
- Check missing values, duplicate rows, invalid values and target labels.
- Print `Class` counts and percentages.
- Verify the feature columns and expected input schema.
- Save a data-inspection summary based on actual results.

### 1.2 Exploratory Data Analysis
Create and save plots for:
- Class counts and class percentages.
- Transaction amount distribution, including a useful view of skew.
- Transaction time distribution.
- Selected feature distributions by class.
- Correlation heatmap.
- Additional plots where they reveal useful patterns.

For each plot, write a concise interpretation based on observed values. Do not infer that a feature causes fraud.

### 1.3 Data splitting and leakage prevention
- Define a defensible train/validation/test strategy.
- Consider the sequential nature of `Time`; document whether a time-aware split or stratified random split is used and why.
- Keep the final test set untouched until final evaluation.
- Fit scalers, imputers, feature selectors and other learned transformations on training data only.
- Use pipelines so cross-validation refits preprocessing within each fold.
- If SMOTE or another resampling method is evaluated, place it inside an imbalanced-learn training pipeline so validation and test data are never resampled.
- Compare class weighting and/or resampling only as controlled experiments; do not assume one is better.

### 1.4 Feature preparation, selection and engineering
- Separate `Class` from input features.
- Decide how `Time` and `Amount` should be handled and document the reasoning.
- Implement at least three feature-selection techniques:
  - Filter: mutual information or an appropriate statistical score.
  - Wrapper: Recursive Feature Elimination (RFE) or RFECV.
  - Embedded: L1-based selection or model-based feature importance.
- Fit selection steps using training data only.
- Compare selected-feature results with a baseline using all eligible features.
- Try justified feature engineering, such as a carefully chosen transformation of `Amount`; retain it only if experiments support it.
- Save feature lists and experiment notes.

### 1.5 Baseline model training
Train all five required algorithms:
- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- Support Vector Machine
- XGBoost Classifier

Use suitable preprocessing per estimator. For example, scaling is important for Logistic Regression and SVM; tree-based models generally do not require standard scaling. Avoid forcing identical preprocessing where it is inappropriate.

Record baseline cross-validation results and training time.

### 1.6 Hyperparameter tuning
- Tune each of the five models using `GridSearchCV` or `RandomizedSearchCV`.
- Use at least three meaningful hyperparameters per model where applicable, with computationally reasonable search spaces.
- Use cross-validation on training data only.
- Choose a scoring metric aligned with fraud detection, such as average precision or recall, and explain the choice.
- Record the search space, best parameters, best CV score and runtime.
- Do not tune on the final test set.

### 1.7 Evaluation and model selection
Evaluate the selected tuned candidates on the untouched test set. Report:
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC / average precision
- Confusion matrix
- Accuracy as a supplementary metric

Also include:
- Baseline-versus-optimized comparison.
- Model comparison table.
- False-positive and false-negative analysis.
- Training-versus-validation/test comparison and overfitting discussion.
- Threshold analysis if probabilities are available; select any threshold using validation data, never the test set.
- Clear explanation of why the final model was selected.

Do not claim that the model is reliable for real banking decisions.

### 1.8 Save the complete inference artifact
- Save the fitted preprocessing-plus-classifier pipeline as a versioned artifact using Joblib.
- Save metadata: expected feature names/order, target mapping, selected threshold if applicable, training date and package versions.
- Ensure the artifact includes every preprocessing step required at inference.
- Write a small verification script that loads the artifact and predicts on a known test example.
- Verify the loaded pipeline gives the same result as the in-memory pipeline.

### Deliverables
- EDA notebook and saved plots.
- Preprocessing and feature-selection code.
- Training and tuning code.
- Evaluation report and comparison tables.
- Saved model pipeline and metadata.
- Reproducibility notes.

### Acceptance criteria
- All five required algorithms have been trained.
- At least three feature-selection techniques have been implemented and compared.
- Tuning uses training-only cross-validation.
- Test metrics are generated from the actual untouched test set.
- Leakage prevention is documented and implemented.
- The saved pipeline reloads and predicts successfully.
- No fabricated statistics or scores appear in the report.

**Do not begin frontend prediction integration until this phase's model artifact and input schema are stable.**

---

## Phase 2 — Build the Python Backend API

### Goal
Expose the saved model through a secure, validated and testable HTTP API.

### Technology
- Python
- FastAPI
- Pydantic
- Uvicorn
- Joblib
- scikit-learn / XGBoost runtime dependencies

### Tasks

#### 2.1 Backend foundation
- Create a FastAPI application.
- Configure settings through environment variables where needed.
- Load the saved model pipeline once during application startup, not on every request.
- Provide clear startup errors if the artifact is missing or incompatible.
- Add CORS configuration restricted to the configured frontend origin(s).

#### 2.2 API endpoints
Implement at least:

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Health and model-loaded status |
| `GET` | `/api/model-info` | Model name, version and expected feature schema |
| `POST` | `/api/predict` | Predict one transaction |
| `POST` | `/api/predict/batch` | Predict multiple transactions, with a sensible maximum batch size |
| `GET` | `/api/metrics` | Return saved, actual model evaluation metrics |
| `GET` | `/api/feature-importance` | Return feature importance only if supported by the selected model/method |

The API must not retrain models when a user requests a prediction.

#### 2.3 Prediction contract
- Define a Pydantic request schema containing exactly the expected feature fields.
- Validate missing, extra, non-numeric and non-finite values.
- Preserve the exact feature order expected by the pipeline.
- Return predicted class and human-readable label.
- Return a probability/score only when the selected estimator supports a meaningful probability output.
- Include a model version and request identifier where useful.
- Never accept or store real card numbers or sensitive cardholder details.

#### 2.4 API tests and documentation
- Test valid predictions for both target classes where suitable test examples exist.
- Test missing fields, extra fields, invalid types, NaN/infinity and oversized batches.
- Test behavior when the model artifact is unavailable.
- Test health and metrics endpoints.
- Use FastAPI's generated OpenAPI/Swagger docs.
- Add structured logging without logging sensitive transaction payloads.

### Deliverables
- FastAPI backend.
- Pydantic request/response schemas.
- API documentation.
- Automated backend tests.
- Backend setup and run instructions.

### Acceptance criteria
- Backend starts with the documented command.
- Health endpoint responds successfully.
- Prediction endpoint uses the saved model pipeline.
- Invalid requests return helpful 4xx responses.
- Automated backend tests pass.
- No model metrics are hardcoded unless they are loaded from a saved, generated evaluation report.

---

## Phase 3 — Build the React + Vite Frontend

### Goal
Create a responsive, professional web interface for FraudGuard AI using React and Vite.

### Required frontend stack
- React
- Vite
- TypeScript preferred
- React Router
- CSS Modules, plain CSS or a consistent styling system
- Recharts or another maintained chart library for charts
- Fetch or Axios for API calls

Do not use Streamlit for the frontend.

### 3.1 Application layout
Build a responsive dashboard with:
- Sidebar navigation.
- Top header with project name and model/API status.
- Main content area.
- Consistent typography, spacing, colors and reusable components.
- Responsive behavior for desktop, tablet and mobile.

### 3.2 Pages
Implement these pages:

#### A. Dashboard
- Show dataset size, legitimate count, fraud count and fraud percentage only when actual dataset metadata is available.
- Show model name/version and API status.
- Display class distribution and model evaluation charts using actual backend data.
- Show a clear label identifying this as an academic prototype.

#### B. Fraud Detection
- Provide a transaction input form for all required model features.
- Make the input experience practical: group fields logically and explain anonymized `V1`–`V28` fields.
- Provide a sample transaction loader using a clearly labeled, non-sensitive example from a local test fixture if available.
- Validate required fields and numeric values.
- Submit to `/api/predict`.
- Show loading, success, validation and API error states.
- Display a prominent result: **Legitimate** or **Potentially fraudulent**.
- Show probability only if the backend supplies a valid score.
- Include a disclaimer that predictions can be wrong and must not be used as the sole basis for real financial decisions.

#### C. Model Comparison
- Show the five required algorithms.
- Display actual baseline and tuned evaluation metrics.
- Use charts/tables for precision, recall, F1, ROC-AUC and PR-AUC.
- Explain that accuracy can be misleading for this imbalanced dataset.
- Do not fabricate missing metrics. Display “Not available” when a metric has not been generated.

#### D. About
- Explain the problem, dataset source, target labels, algorithms and technology stack.
- Describe the prototype's limitations.
- Include project authorship/academic details only when supplied by the user.

### 3.3 Frontend engineering requirements
- Create reusable components for cards, charts, tables, form fields, badges and alerts.
- Centralize API base URL configuration using Vite environment variables, for example `VITE_API_BASE_URL`.
- Do not hardcode localhost URLs in production code.
- Add typed API service functions and TypeScript request/response types.
- Add form validation and accessible labels.
- Provide loading skeletons or clear loading indicators.
- Provide empty states and actionable error messages.
- Keep secrets out of frontend environment variables; Vite variables are public in the browser.
- Do not place model logic or model artifacts in the browser.

### Deliverables
- React + Vite frontend.
- Responsive pages and reusable components.
- API service layer and types.
- Frontend tests for important components and form behavior.
- Frontend setup/run instructions.

### Acceptance criteria
- Frontend starts with the documented command.
- Navigation works.
- Dashboard displays actual API-provided values.
- Valid transaction inputs reach the backend and display the response.
- Invalid inputs are handled clearly.
- Loading and API error states work.
- Frontend works at desktop and mobile widths.

---

## Phase 4 — Integrate and Test the Full Application

### Goal
Verify that the React frontend, FastAPI backend and saved ML pipeline work together.

### Tasks
- Configure local frontend and backend URLs.
- Verify CORS and environment configuration.
- Test the full flow: open app → enter transaction → call API → load model → display prediction.
- Verify model information and metrics pages use backend data.
- Test batch predictions if exposed in the UI.
- Test missing model, backend unavailable, invalid input and malformed API responses.
- Check browser console and backend logs.
- Verify the same input produces consistent output for a deterministic model pipeline.
- Check that prediction requests do not trigger training.
- Add integration tests where practical.

### Deliverables
- Working end-to-end local application.
- Integration test results.
- Troubleshooting documentation.

### Acceptance criteria
- Frontend and backend communicate without CORS or connection errors.
- A valid example transaction produces a result.
- Error cases show useful messages rather than crashing the app.
- All automated tests pass.

---

## Phase 5 — UI Polish, Accessibility and Quality Assurance

### Goal
Improve usability and reliability without changing verified model behavior.

### Tasks
- Refine dashboard layout and visual hierarchy.
- Ensure charts have titles, labels, legends and readable tooltips.
- Check color contrast and do not rely on color alone to convey fraud status.
- Add keyboard-accessible navigation and form controls.
- Check responsive layout at common viewport widths.
- Check browser refresh and direct navigation to each route.
- Run frontend linting, type checks and tests.
- Run backend formatting/linting and tests.
- Remove unused code, debug output and placeholder content.
- Confirm no fake/demo metrics remain in production UI.
- Add clear academic-prototype and model-limitation notices.

### Deliverables
- Polished responsive interface.
- QA checklist and test results.
- Clean codebase.

### Acceptance criteria
- No known critical UI defects.
- No broken routes or controls.
- No console errors during normal use.
- Lint, type-check and test commands pass.

---

## Phase 6 — Documentation and Academic Report

### Goal
Prepare the project for review, assessment and demonstration.

### Tasks
- Update root README with overview, features, architecture and screenshots.
- Document dataset source, download instructions, expected file path and license considerations.
- Document installation and run commands for backend and frontend.
- Document environment variables with a safe `.env.example`.
- Document API endpoints and example request/response bodies.
- Document model training, split strategy, leakage prevention, feature selection and tuning.
- Include actual plots, metrics, comparison tables and confusion matrix.
- Explain false positives, false negatives, imbalance and limitations.
- Prepare the technical report using the instructor's required chapter structure.
- Prepare a separate user manual with screenshots and step-by-step usage.
- Prepare presentation slides and a live-demo script.
- Do not claim uncompleted work or fabricate experimental findings.

### Deliverables
- README.
- API documentation.
- Technical report.
- User manual.
- Presentation and demo checklist.

### Acceptance criteria
- A new user can install and run the project by following the README.
- Report results match the generated experiment outputs.
- User manual accurately matches the implemented interface.
- Presentation demonstrates the actual working application.

---

## Phase 7 — Deployment

### Goal
Deploy the frontend and backend using suitable free-tier services, subject to current provider limits and compatibility.

### Tasks
- Select hosting providers that support the project's current Python and Node requirements.
- Deploy the FastAPI backend and ensure the model artifact is available to it.
- Deploy the React + Vite frontend as a static site.
- Configure the frontend production API URL through `VITE_API_BASE_URL`.
- Configure backend CORS for the deployed frontend origin.
- Set required environment variables in the hosting provider dashboard.
- Never commit secrets or private environment files.
- Verify health, model info, metrics and prediction endpoints after deployment.
- Test the deployed frontend-to-backend prediction flow.
- Record actual deployment URLs and any free-tier limitations.
- If a provider's free tier cannot reliably host the model, explain the limitation and select a compatible alternative rather than claiming deployment succeeded.

### Deliverables
- Deployed frontend URL, if successful.
- Deployed backend URL, if successful.
- Deployment configuration notes.
- Post-deployment test results.

### Acceptance criteria
- Public frontend loads successfully.
- Backend health check is reachable.
- Frontend calls the deployed backend successfully.
- A prediction works in the deployed application.
- No secrets are exposed in the repository or browser bundle.

---

## Phase 8 — Final Verification and Handover

### Goal
Ensure the repository is complete, reproducible and ready for instructor evaluation.

### Tasks
- Run all backend, frontend and integration tests.
- Re-run the documented model-artifact loading check.
- Verify that all required project deliverables exist.
- Check Git status and remove accidental datasets, secrets, caches and temporary files.
- Confirm that documentation and screenshots reflect the final version.
- Prepare a concise demo flow:
  1. Introduce the problem and dataset.
  2. Explain class imbalance and EDA.
  3. Show preprocessing and the three feature-selection methods.
  4. Explain the five algorithms and hyperparameter tuning.
  5. Present actual test metrics and confusion matrix.
  6. Open the React application.
  7. Submit a transaction example and explain the result.
  8. Explain limitations and future improvements.
- Record known limitations honestly.

### Final acceptance criteria
- [ ] Five required models trained and compared.
- [ ] Three or more feature-selection methods evaluated.
- [ ] Feature engineering documented.
- [ ] Hyperparameter tuning and cross-validation completed.
- [ ] Final test metrics and error analysis generated.
- [ ] Complete fitted pipeline saved and reload-tested.
- [ ] FastAPI backend implemented and tested.
- [ ] React + Vite frontend implemented and tested.
- [ ] End-to-end integration verified.
- [ ] README, technical report and user manual completed.
- [ ] Presentation/demo materials prepared.
- [ ] Deployment tested, or hosting limitations documented.
- [ ] Repository checked for secrets and unintended data files.

---

## Expected Final Architecture

```text
                 User
                  |
                  v
        React + Vite Frontend
                  |
          HTTP / JSON API
                  |
                  v
          FastAPI Backend
                  |
          Validated Features
                  |
                  v
       Saved ML Pipeline (Joblib)
       Preprocessing + Classifier
                  |
                  v
      Prediction + Optional Score
                  |
                  v
        React Results Interface
```

The training workflow is separate from live prediction:

```text
creditcard.csv
      |
      v
Inspection + EDA
      |
      v
Train / Validation / Test Split
      |
      v
Preprocessing + Feature Selection
      |
      v
Train Five Classifiers
      |
      v
Cross-Validation + Hyperparameter Tuning
      |
      v
Untouched Test Evaluation
      |
      v
Save Complete Best Pipeline
      |
      v
FastAPI loads saved pipeline for predictions
```

## Required OpenCode Phase Workflow

At the start of each phase:

1. State the phase number and goal.
2. Inspect relevant existing files.
3. List the implementation steps.
4. Implement the phase.
5. Run relevant tests and commands.
6. Fix failures caused by the implementation.
7. Update documentation.
8. Summarize files changed, commands run, test results and any blockers.
9. Mark the phase complete only when its acceptance criteria pass.
10. Stop and ask for user input if a required external decision or file is missing.

**Start with Phase 0, then complete Phase 1 (the ML model) before building the backend and React frontend.**
