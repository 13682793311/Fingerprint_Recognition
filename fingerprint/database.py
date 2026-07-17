"""SQLite persistence for enrolled fingerprint templates."""

from dataclasses import dataclass
from pathlib import Path
import sqlite3
from typing import Iterable

from .extractor import FingerprintTemplate


@dataclass(frozen=True)
class Enrollment:
    person_id: str
    name: str
    finger_id: str
    template_count: int


class FingerprintDatabase:
    def __init__(self, path: str | Path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self.connection.execute("PRAGMA foreign_keys = ON")
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY,
                person_id TEXT NOT NULL UNIQUE,
                name TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS fingerprint_templates (
                id INTEGER PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                finger_id TEXT NOT NULL,
                source_path TEXT NOT NULL,
                template_json TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(user_id, finger_id, source_path)
            );
            """
        )
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()

    def enroll(
        self,
        person_id: str,
        name: str,
        finger_id: str,
        template: FingerprintTemplate,
        source_path: str,
    ) -> None:
        person_id = person_id.strip()
        name = name.strip()
        finger_id = finger_id.strip()
        if not person_id or not name or not finger_id:
            raise ValueError("person_id, name and finger_id are required")
        with self.connection:
            self.connection.execute(
                """
                INSERT INTO users(person_id, name) VALUES (?, ?)
                ON CONFLICT(person_id) DO UPDATE SET name = excluded.name
                """,
                (person_id, name),
            )
            user_id = self.connection.execute(
                "SELECT id FROM users WHERE person_id = ?", (person_id,)
            ).fetchone()[0]
            self.connection.execute(
                """
                INSERT INTO fingerprint_templates(
                    user_id, finger_id, source_path, template_json
                ) VALUES (?, ?, ?, ?)
                ON CONFLICT(user_id, finger_id, source_path)
                DO UPDATE SET template_json = excluded.template_json
                """,
                (user_id, finger_id, str(source_path), template.to_json()),
            )

    def replace_finger_templates(
        self,
        person_id: str,
        name: str,
        finger_id: str,
        templates: Iterable[tuple[FingerprintTemplate, str]],
    ) -> None:
        person_id = person_id.strip()
        name = name.strip()
        finger_id = finger_id.strip()
        entries = tuple(templates)
        if not person_id or not name or not finger_id:
            raise ValueError("person_id, name and finger_id are required")
        if len(entries) != 2:
            raise ValueError("Exactly two fingerprint templates are required")
        if len({source_path for _, source_path in entries}) != 2:
            raise ValueError("Fingerprint template source paths must be distinct")
        payloads = tuple(
            (finger_id, source_path, template.to_json())
            for template, source_path in entries
        )
        with self.connection:
            self.connection.execute(
                """
                INSERT INTO users(person_id, name) VALUES (?, ?)
                ON CONFLICT(person_id) DO UPDATE SET name = excluded.name
                """,
                (person_id, name),
            )
            user_id = self.connection.execute(
                "SELECT id FROM users WHERE person_id = ?", (person_id,)
            ).fetchone()[0]
            self.connection.execute(
                """
                DELETE FROM fingerprint_templates
                WHERE user_id = ? AND finger_id = ?
                """,
                (user_id, finger_id),
            )
            self.connection.executemany(
                """
                INSERT INTO fingerprint_templates(
                    user_id, finger_id, source_path, template_json
                ) VALUES (?, ?, ?, ?)
                """,
                (
                    (user_id, stored_finger_id, source_path, template_json)
                    for stored_finger_id, source_path, template_json in payloads
                ),
            )

    def get_templates(
        self, person_id: str, finger_id: str
    ) -> list[FingerprintTemplate]:
        rows = self.connection.execute(
            """
            SELECT template_json
            FROM fingerprint_templates AS templates
            JOIN users ON users.id = templates.user_id
            WHERE users.person_id = ? AND templates.finger_id = ?
            ORDER BY templates.id
            """,
            (person_id, finger_id),
        ).fetchall()
        return [FingerprintTemplate.from_json(row[0]) for row in rows]

    def list_enrollments(self) -> list[Enrollment]:
        rows = self.connection.execute(
            """
            SELECT users.person_id, users.name, templates.finger_id, COUNT(*)
            FROM fingerprint_templates AS templates
            JOIN users ON users.id = templates.user_id
            GROUP BY users.person_id, users.name, templates.finger_id
            ORDER BY users.person_id, templates.finger_id
            """
        ).fetchall()
        return [Enrollment(*row) for row in rows]

    def delete_finger(self, person_id: str, finger_id: str) -> int:
        with self.connection:
            cursor = self.connection.execute(
                """
                DELETE FROM fingerprint_templates
                WHERE finger_id = ? AND user_id = (
                    SELECT id FROM users WHERE person_id = ?
                )
                """,
                (finger_id, person_id),
            )
            deleted = cursor.rowcount
            self.connection.execute(
                """
                DELETE FROM users
                WHERE person_id = ?
                  AND NOT EXISTS (
                      SELECT 1 FROM fingerprint_templates
                      WHERE user_id = users.id
                  )
                """,
                (person_id,),
            )
        return deleted
