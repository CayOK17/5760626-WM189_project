# Development Log (Student ID: 5760626)

| Date | Change made | Test performed | Issue or bug | Resolution |
| --- | --- | --- | --- | --- |
| 2026-12-08 | Created repo structure, data folder, venv, README and DEVLOG | git status and git ls-files to check tracked files | Activation script blocked by PowerShell execution policy; git push returned 403 because of a saved login for the wrong GitHub account | Set execution policy to RemoteSigned for current user; cleared the saved GitHub credential and signed in again |
