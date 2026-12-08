# Development Log (Student ID: 5760626)

| Date | Change made | Test performed | Issue or bug | Resolution |
| --- | --- | --- | --- | --- |
| 2026-12-08 | Created repo structure, data folder, venv, README and DEVLOG | git status and git ls-files to check tracked files | Activation script blocked by PowerShell execution policy; git push returned 403 because of a saved login for the wrong GitHub account | Set execution policy to RemoteSigned for current user; cleared the saved GitHub credential and signed in again |
| 2026-12-08 | Added src/models.py, src/loader.py and src/main.py (Task, Policy and Dataset dataclasses, CSV loader with validation, entry point) | Ran python -m src.main 5760626: reported 42 tasks, 194 hours, 47 edges, 6 mandatory tasks, 76 hours, 15 max tasks; greedy-failure set loaded with 4 tasks and 0 edges | ModuleNotFoundError: No module named 'src' when running loader.py and main.py with the VS Code run button; git add failed because I was in the parent folder | Ran as a module from the project root with python -m src.main 5760626; moved into the project folder before using git |
