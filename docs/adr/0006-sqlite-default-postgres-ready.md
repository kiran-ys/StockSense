# 0006 — SQLite by default, PostgreSQL-ready

**Status:** accepted (Stage A)

**Context.** One user on one laptop needs zero setup; a server deployment needs a real database.

**Decision.** One SQLAlchemy layer with dialect-aware upserts. Core tables (prices, news, trades, signals …) are
versioned with Alembic; derived tables are rebuilt by the pipeline. `DATABASE_URL` selects SQLite or PostgreSQL.
CI runs the database tests on both.

**Consequences.** Local runs need nothing extra. SQLite's write-ahead log must be checkpointed after each run:
a WAL file that had been committed to git was once deleted by a branch switch, losing recent writes. The WAL is
now ignored by git and checkpointed after every pipeline run.
