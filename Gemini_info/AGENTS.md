# Project Environment Rules

## Conda Environment (`emolecules`)

- **Always** run all commands, scripts, tests, linters, builds, package installations (`pip`, `conda`, `python`, `pytest`, etc.), and other project tooling through the `emolecules` conda environment.
- Never use the base conda environment or system Python for anything in this project.
- Because each shell command runs in a fresh session, explicitly invoke commands via `conda run -n emolecules <command>` (or activate `emolecules` in the same command before running).
