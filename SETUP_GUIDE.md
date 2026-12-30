# Python Virtual Environment Setup Guide (macOS)

This guide walks you through setting up an isolated Python virtual environment (`venv`) on **macOS** for the **Bus Fleet Maintenance Predictor with Maintenance Calendar Export** project.

Using a virtual environment ensures that project dependencies (`pandas`, `scikit-learn`, `streamlit`, etc.) do not conflict with your system Python or other projects.

---

## 1. Prerequisites: Verify Python 3 on macOS

Open **Terminal** (`Cmd + Space`, type `Terminal`, press `Enter`) and run:

```bash
python3 --version
```

You should see Python **3.10 or higher** (for example, `Python 3.11.x` or `Python 3.12.x`).

If `python3` is missing or outdated, install it using [Homebrew](https://brew.sh/):

```bash
brew install python
```

---

## 2. Navigate to the Project Directory

Move into the project root folder:

```bash
cd /Users/himanshukatiyara/ML
```

---

## 3. Create a Virtual Environment

Create a virtual environment named `.venv` inside the project root:

```bash
python3 -m venv .venv
```

> **Note:** `.venv` is already listed in `.gitignore`, so it will not be committed to Git.

---

## 4. Activate the Virtual Environment

Activate the environment in your macOS (`zsh` or `bash`) terminal:

```bash
source .venv/bin/activate
```

Once activated, your terminal prompt will show `(.venv)` at the beginning:

```text
(.venv) user@MacBook ML %
```

Verify that `python` and `pip` now point inside `.venv`:

```bash
which python
which pip
```

Both paths should end with `.venv/bin/python` and `.venv/bin/pip`.

---

## 5. Upgrade `pip` and Install Dependencies

Upgrade `pip` first, then install all required libraries from `requirements.txt`:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Verify installed packages:

```bash
pip list
```

---

## 6. Deactivating and Reactivating Later

- **Deactivate** when you finish working:
  ```bash
  deactivate
  ```
- **Reactivate** next time you open Terminal:
  ```bash
  cd /Users/himanshukatiyara/ML
  source .venv/bin/activate
  ```

---

## 7. Using the Virtual Environment in VS Code / Jupyter

- **VS Code:** Press `Cmd + Shift + P`, search for **Python: Select Interpreter**, and choose `./.venv/bin/python`.
- **Jupyter Notebooks:** When opening `notebooks/01_eda_and_prototyping.ipynb`, select the `.venv` Python kernel in the top-right kernel picker (or run `jupyter notebook` from inside the activated `.venv`).

---

## 8. Common macOS Troubleshooting

| Issue | Fix |
| --- | --- |
| `command not found: python` | Make sure the virtual environment is activated (`source .venv/bin/activate`), or use `python3`. |
| `zsh: permission denied` | Run without `sudo`. Never use `sudo pip install` inside a virtual environment. |
| `ModuleNotFoundError` when running `streamlit` | Confirm you ran `pip install -r requirements.txt` *after* activating `.venv`, and run `python -m streamlit run app/streamlit_app.py`. |
| Recreating a broken environment | Remove it with `rm -rf .venv` and repeat Steps 3–5. |
