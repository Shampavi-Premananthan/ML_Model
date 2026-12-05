# Update the repository and deploy the app

## 1. Replace your files
Unzip, then copy **everything inside** the `ML_Model-main` folder into your local repository
folder and replace existing files. Include the hidden `.streamlit` folder and `.gitignore`.
Do not delete your repository's `.git` folder.

## 2. Check it runs (Python 3.11)

    pip install -r requirements.txt
    python -m pytest
    streamlit run app/streamlit_app.py

All 17 tests should pass.

## 3. Commit and push

    git status
    git add .
    git commit -m "Add web app, EDA figures, data check, report and presentation"
    git push

In `git status`, no `.csv` file under `data/` should appear: `.gitignore` excludes them.
The report and slides show your name and index number. If the repository is public and you
do not want that online, leave `reports/CardioGuard_SL_*` out of the commit.

## 4. Deploy on Streamlit Community Cloud
1. Go to https://share.streamlit.io and sign in with GitHub.
2. Create a new app from your repository and branch.
3. Main file path: `app/streamlit_app.py`
   (if `app` sits inside a subfolder of your repository, include that folder in the path).
4. In the advanced settings, choose Python 3.11.
5. Deploy, then open the link in a private window to confirm it loads and shows an estimate.

## 5. After deploying
Add the app link to `README.md`, and to the report and slides if your rubric asks for it.
Commit and push again.
