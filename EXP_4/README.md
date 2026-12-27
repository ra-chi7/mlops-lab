<<<<<<< HEAD
# Module 4 – Experiment 4: Containerizing the ML Model

This project follows the MITE MLOps syllabus experiment:
1. Train a simple Scikit-learn classification model.
2. Save the model using Joblib.
3. Serve the model through a FastAPI REST API.
4. Create a Dockerfile.
5. Build and run the Docker container.

The example uses the built-in Iris dataset, so no separate dataset download is required.

## Project files

- `train.py` – trains and evaluates the classifier, then creates `model.pkl`.
- `app.py` – loads the saved model and exposes prediction endpoints.
- `requirements.txt` – Python dependencies.
- `Dockerfile` – builds an image and trains the model inside it.
- `.dockerignore` – excludes local environments and temporary files.

## A. Run locally on Windows PowerShell

Use Python 3.12 (recommended for this prepared environment) or another Python version compatible with the installed Scikit-learn wheels.

```powershell
py -3.12 -m venv mlops_env
.\mlops_env\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python train.py
uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

Open the interactive API documentation:
`http://127.0.0.1:8000/docs`

Health check:
`http://127.0.0.1:8000/health`

## B. Test a prediction

In Swagger (`/docs`), expand `POST /predict`, select **Try it out**, and submit:

```json
{
  "features": [5.1, 3.5, 1.4, 0.2]
}
```

Feature order (centimetres):
1. sepal length
2. sepal width
3. petal length
4. petal width

The response includes the predicted Iris class and probabilities. Exact floating-point values may vary slightly by dependency version.

## C. Build and run with Docker

Install and start Docker Desktop first. Open PowerShell in this project directory:

```powershell
docker --version
docker build -t iris-ml-api .
docker run --name iris-ml-container -p 8000:8000 iris-ml-api
```

Then open `http://localhost:8000/docs`.

Stop the container from its terminal with `Ctrl+C`, or from another terminal:

```powershell
docker stop iris-ml-container
docker rm iris-ml-container
```

## D. Useful Docker commands

```powershell
docker images
docker ps
docker ps -a
docker logs iris-ml-container
```

## Expected workflow

Dataset (Iris built into Scikit-learn) → model training → evaluation → Joblib serialization (`model.pkl`) → FastAPI prediction API → Docker image → running container.

## Troubleshooting

- If `py -3.12` is unavailable, run `py --list` and use an installed Python version supported by Scikit-learn. Python 3.12 is used in the Docker image.
- If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate again.
- If port 8000 is already in use, use another host port, for example `docker run --name iris-ml-container -p 8001:8000 iris-ml-api`, then open `http://localhost:8001/docs`.
- If local API startup says `model.pkl` is missing, run `python train.py` first.
=======
# Automating ML Model Testing and Training Using GitHub Actions

## Aim
To implement a simple CI workflow that automatically tests and trains an Iris
flower classification model whenever code is pushed to GitHub or a pull request
is created for the `main` branch.

## Requirements
- Python 3.11 or later
- Git
- A GitHub account
- Internet access for installing packages and running GitHub Actions

## Project files
- `train.py` — trains a Logistic Regression model using the Iris dataset.
- `test_model.py` — checks that the model achieves at least 80% test accuracy.
- `requirements.txt` — lists the Python dependencies.
- `.github/workflows/ml-ci.yml` — defines the GitHub Actions automation.

## Run locally (Windows Command Prompt)
Open Command Prompt in this project folder and run:

```cmd
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python train.py
pytest -v
```

The training program saves `iris_model.joblib` in the project folder.
The model file is generated when you run the training program; it is not
required to be committed to GitHub.

## Run through GitHub Actions
1. Create a new, empty repository on GitHub named `iris-ml-cicd`.
2. In Command Prompt, change directory to this project folder.
3. Run the following commands:

```cmd
git init
git add .
git commit -m "Add Iris ML CI pipeline"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/iris-ml-cicd.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your GitHub username. If Git asks you to sign in,
complete the authentication prompt.

4. Open your GitHub repository and select the **Actions** tab.
5. Open **ML CI Pipeline** to see the automated dependency installation,
   test execution, and model training steps.

## Demonstrating a failed test
Temporarily change the assertion in `test_model.py` from `0.80` to `1.01`.
Run `pytest -v` locally to confirm that the test fails. Commit and push that
change to see GitHub Actions report a failed test. Then restore the threshold
to `0.80`, commit, and push again.

## What this experiment demonstrates
- **Continuous Integration (CI):** GitHub Actions automatically installs
  dependencies and runs tests when code is pushed or a pull request is opened.
- **Automated ML training:** The workflow trains the model only after tests pass.
- **Not included:** This basic experiment does not deploy the trained model
  to a production server or cloud endpoint.
>>>>>>> bcfb49a676d995957abb88ef51820405c903b718
