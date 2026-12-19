# Update the existing GitHub project

This ZIP has a corrected v2 source tree and synthetic demo artifacts only. It does not contain a .git directory, real data, or private model artifacts.

1. Extract the ZIP into Downloads.
2. Open Terminal / VS Code terminal in the existing Git repository.
3. Run `git status` and confirm there are no uncommitted changes. If there are, save or commit them first.
4. Create a new branch: `git switch -c rentwise-v2-corrected`.
5. Copy over the corrected tree (adjust paths if needed). On macOS:
   ```bash
   rsync -av ~/Downloads/RentWise-Yerevan-Corrected/ ~/Desktop/RentWise-Yerevan/
   ```
   Do not add --delete: preserve existing local raw data and repository history.
6. Run `git status --short` and inspect the changed files. Raw rental CSVs, real SQLite files and real model artifacts must not appear as new staged files. Only explicitly synthetic demo database/model are intended to be shared.
7. Run the tests as described in the README. Once satisfied:
   ```bash
   git add -A
   git status --short
   git diff --cached --stat
   git commit -m "Complete and verify RentWise v2"
   git push -u origin rentwise-v2-corrected
   ```
8. On GitHub, open a pull request from rentwise-v2-corrected into main. Keep the old deployment branch until the new version has been checked independently.
9. For deployment, configure Streamlit to use the new branch and app/main.py. The public demo is synthetic. An independently hosted FastAPI service would be required for a public REST URL; it can run locally for the defense. No real-data publication or live scraping is implied.

If your existing files have different names or your repository is not on Desktop, change only the paths. Do not delete the original repo or paste credentials into GitHub.
