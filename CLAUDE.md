# Ronnie: working rules for Claude Code

## Every change must be testable by hand
- Each new or changed feature gets a check the user can run with `python -m app.<module> ...`.
  It must work from `backend/` locally and inside the container (`docker compose exec backend python -m app.<module> ...`).
- The check prints readable results (what went in, what came out, before/after where useful) and needs no pytest.
- Add an example command for it to the README "Try each part from the command line" table.
- End every summary with the exact commands to try.
- pytest tests are still written as well; they are the regression net, the CLI checks are for the user.

## Safety
- Tests and CLI checks use a throwaway database (a temp file or `--db`), never the real `/srv/data/companion.db`.
- Never print secrets (.env values, API keys); mask them.
- The user's email address is private: never send it to external services.

## Project notes
- Backend: FastAPI in `backend/app`, code bind-mounted into the container with `--reload`.
- Logs: `docker compose logs -f backend`.
- Run tests: `cd backend && python -m pytest -q`.
