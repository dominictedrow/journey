# Questioning: Phase 12 · Windows migration

> Ask Dom **one question at a time**. Record each answer under the question as `**A:**`. When every question is answered, write `docs/components/12_windows_migration.md`, covering interfaces, config keys, tests and acceptance criteria.
> Spec reference: —

1. Windows version, CPU, RAM, disk layout, and where the project should live (e.g. `C:\dev\quant_trader`)?
   **A:** (S09, detected) Windows 11 Home 10.0.26300, desktop. Intel i5-14400F (10 cores / 16 threads),
   16 GB RAM, NVIDIA RTX 5070 (torch CUDA works in conda `ai`). C: 930 GB NTFS (297 GB free),
   D: 1.86 TB NTFS (empty). Project lives at `C:\Users\blazi\AI_projects\Vibe_models\quant_pipeline`
   (Dom cloned it there). Python env: conda `ai`, no venv (Dom, D-047).
2. Docker Desktop (WSL2 backend), or Postgres native on Windows?
   **A:** Docker Desktop (already installed). `qt_db` + `qt_db_backup` run there, migrations at 010 (S09).
   To do: turn on "Start Docker Desktop when you sign in" (Dom).
3. Train natively on Windows or in WSL2? (Recommended: native; WSL2 only if Triton issues appear.)
   **A:** Native Windows, conda `ai` (Dom, S09). WSL2 only if a library proves Linux-only.
4. How do data, models and the DB dump move across (external drive, network share, cloud)?
   **A:** Nothing moves. Dom: "rebuild data" on Windows by backfill, no Mac dump/restore (S09).
   Secrets were copied by hand into the Windows `.env` (done S09).
5. Does the Mac keep running anything after the migration, or does Windows take over completely?
   **A:** Switch over immediately (Dom, S09): stop the Mac `com.qt.scheduler` as soon as the Windows
   scheduler works; Windows takes over completely. Consequence: the open unattended-run gates
   (Phase 3 criterion 7, 0/3; Phase 2's 5 days) restart counting on Windows. The Mac's runs until
   then still prove the code, but don't count toward the Windows gates.
6. Should the Windows PC run 24/7 with auto-login, Task Scheduler at boot, and wake timers?
   **A:** Always on, no sleep (Dom, S09). The PC never sleeps (the monitor may). The scheduler starts at
   logon via Task Scheduler and restarts on failure. No auto-login and no wake timers, so after a reboot
   or power cut the jobs resume only once Dom signs in (an alert should make a missed sign-in visible).
