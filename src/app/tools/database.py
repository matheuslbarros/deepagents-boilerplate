"""CRUD tools over a small SQLite database.

Safety comes from the shape of the tools, not from the prompt:

- Only tables and columns listed in `SCHEMA` can be touched. Identifiers are
  checked against it before they go into SQL; values are always bound as
  parameters, so model output never becomes SQL text.
- There's no raw-SQL tool.
- Deleting is a separate tool, so it can require human approval (see
  `app/agents/database.py`).

To adapt this to your own data, edit `SCHEMA`.
"""

from __future__ import annotations

import functools
import sqlite3
from collections.abc import Callable, Generator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any, Literal

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

SCHEMA: dict[str, dict[str, str]] = {
    "contacts": {
        "name": "TEXT NOT NULL",
        "email": "TEXT",
        "company": "TEXT",
        "notes": "TEXT",
    },
    "tasks": {
        "title": "TEXT NOT NULL",
        "status": "TEXT NOT NULL DEFAULT 'open'",
        "due_date": "TEXT",
        "contact_id": "INTEGER REFERENCES contacts(id)",
    },
}
"""Table name to its columns. Every table also gets `id` and `created_at`."""

Table = Literal["contacts", "tasks"]
MAX_ROWS = 100


class DatabaseError(ValueError):
    """A request the database layer refuses, explained for the model."""


class Database:
    """Thin, allowlisted access to the SQLite file."""

    def __init__(self, path: Path) -> None:
        self.path = path

    @contextmanager
    def connect(self) -> Generator[sqlite3.Connection]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            with conn:
                yield conn

    def init(self) -> None:
        with self.connect() as conn:
            for table, columns in SCHEMA.items():
                cols = ", ".join(f"{name} {kind}" for name, kind in columns.items())
                conn.execute(
                    f"CREATE TABLE IF NOT EXISTS {table} ("
                    "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                    f"{cols}, "
                    "created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"
                )

    @staticmethod
    def _columns(table: str, names: list[str] | set[str], *, allow_id: bool = False) -> None:
        if table not in SCHEMA:
            raise DatabaseError(f"Unknown table {table!r}. Tables: {', '.join(SCHEMA)}.")
        allowed = set(SCHEMA[table]) | ({"id", "created_at"} if allow_id else set())
        unknown = set(names) - allowed
        if unknown:
            raise DatabaseError(
                f"Unknown column(s) {sorted(unknown)} for {table}. "
                f"Columns: {', '.join(sorted(allowed))}."
            )

    def create(self, table: str, data: dict[str, Any]) -> dict[str, Any]:
        if not data:
            raise DatabaseError("Nothing to insert.")
        self._columns(table, list(data))
        cols = ", ".join(data)
        marks = ", ".join("?" for _ in data)
        with self.connect() as conn:
            cursor = conn.execute(
                f"INSERT INTO {table} ({cols}) VALUES ({marks})",  # noqa: S608
                list(data.values()),
            )
            row_id = cursor.lastrowid
        return self.get(table, row_id or 0)

    def get(self, table: str, row_id: int) -> dict[str, Any]:
        rows = self.read(table, {"id": row_id}, limit=1)
        if not rows:
            raise DatabaseError(f"No {table} row with id {row_id}.")
        return rows[0]

    def read(
        self, table: str, filters: dict[str, Any] | None = None, limit: int = 20
    ) -> list[dict[str, Any]]:
        filters = filters or {}
        self._columns(table, list(filters), allow_id=True)
        where = " AND ".join(f"{col} = ?" for col in filters) or "1 = 1"
        limit = max(1, min(limit, MAX_ROWS))
        with self.connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM {table} WHERE {where} ORDER BY id LIMIT ?",  # noqa: S608
                [*filters.values(), limit],
            ).fetchall()
        return [dict(row) for row in rows]

    def update(self, table: str, row_id: int, data: dict[str, Any]) -> dict[str, Any]:
        if not data:
            raise DatabaseError("Nothing to update.")
        self._columns(table, list(data))
        assignments = ", ".join(f"{col} = ?" for col in data)
        with self.connect() as conn:
            cursor = conn.execute(
                f"UPDATE {table} SET {assignments} WHERE id = ?",  # noqa: S608
                [*data.values(), row_id],
            )
            if cursor.rowcount == 0:
                raise DatabaseError(f"No {table} row with id {row_id}.")
        return self.get(table, row_id)

    def delete(self, table: str, row_id: int) -> dict[str, Any]:
        row = self.get(table, row_id)
        with self.connect() as conn:
            conn.execute(f"DELETE FROM {table} WHERE id = ?", [row_id])  # noqa: S608
        return row


# --- Tool input schemas ---------------------------------------------------


class CreateInput(BaseModel):
    table: Table
    data: dict[str, Any] = Field(description="Column values for the new row.")


class ReadInput(BaseModel):
    table: Table
    filters: dict[str, Any] | None = Field(
        default=None, description="Exact-match filters, e.g. {'status': 'open'}."
    )
    limit: int = Field(default=20, ge=1, le=MAX_ROWS)


class UpdateInput(BaseModel):
    table: Table
    id: int
    data: dict[str, Any] = Field(description="Columns to change and their new values.")


class DeleteInput(BaseModel):
    table: Table
    id: int


def build_database_tools(db: Database) -> list[BaseTool]:
    """Bind the four CRUD tools to one database file."""
    db.init()
    tables = "; ".join(f"{t}({', '.join(cols)})" for t, cols in SCHEMA.items())

    def guarded[**P](fn: Callable[P, Any]) -> Callable[P, Any]:
        """Turn refusals into a message the model can read and recover from."""

        @functools.wraps(fn)
        def run(*args: P.args, **kwargs: P.kwargs) -> Any:
            try:
                return fn(*args, **kwargs)
            except (DatabaseError, sqlite3.IntegrityError) as error:
                return f"Error: {error}"

        return run

    @guarded
    def create_record(table: Table, data: dict[str, Any]) -> dict[str, Any]:
        return db.create(table, data)

    @guarded
    def read_records(
        table: Table, filters: dict[str, Any] | None = None, limit: int = 20
    ) -> list[dict[str, Any]]:
        return db.read(table, filters, limit)

    @guarded
    def update_record(table: Table, id: int, data: dict[str, Any]) -> dict[str, Any]:
        return db.update(table, id, data)

    @guarded
    def delete_record(table: Table, id: int) -> dict[str, Any]:
        return db.delete(table, id)

    return [
        StructuredTool.from_function(
            create_record,
            name="create_record",
            description=f"Insert a row and return it. Tables and columns: {tables}.",
            args_schema=CreateInput,
        ),
        StructuredTool.from_function(
            read_records,
            name="read_records",
            description="List rows from a table, optionally filtered by exact column values.",
            args_schema=ReadInput,
        ),
        StructuredTool.from_function(
            update_record,
            name="update_record",
            description="Change columns of one row by id and return the updated row.",
            args_schema=UpdateInput,
        ),
        StructuredTool.from_function(
            delete_record,
            name="delete_record",
            description="Delete one row by id. A person must approve every delete.",
            args_schema=DeleteInput,
        ),
    ]
