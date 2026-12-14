Quick Git push commands (PowerShell):

```powershell
cd "d:\projects all\legal_aid"
git init
git add .
git commit -m "Initial commit: legal_aid project"
# Create a GitHub repo (use gh CLI or create via web) then set remote:
# gh repo create <owner>/<repo> --public --source=. --remote=origin
git remote add origin https://github.com/<your-username>/<repo>.git
git branch -M main
git push -u origin main
```
