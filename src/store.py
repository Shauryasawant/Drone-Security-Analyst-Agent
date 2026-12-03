"""SQLite persistence and query helpers for patrol frames and events."""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.schema import Alert, Event, Telemetry


def _normalize_timestamp(timestamp: str) -> str:
    """Convert an ISO-8601 timestamp to a sortable UTC string."""
    parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("Timestamps must include a timezone.")
    return parsed.astimezone(timezone.utc).isoformat(timespec="microseconds").replace(
        "+00:00", "Z"
    )


class SQLiteStore:
    """Stores patrol data and provides filters used by later app components."""

    def __init__(self, database_path: str | Path):
        self.connection = sqlite3.connect(database_path)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys = ON")
        self._create_tables()

    def close(self) -> None:
        """Close the database connection."""
        self.connection.close()

    def clear_data(self) -> None:
        """Clear all patrol data before rebuilding a dedicated simulation database."""
        self.connection.executescript(
            """
            DELETE FROM alerts;
            DELETE FROM events;
            DELETE FROM telemetry;
            DELETE FROM frames;
            DELETE FROM frame_search;
            """
        )
        self.connection.commit()

    def _create_tables(self) -> None:
        """Create the data tables and the full-text search index."""
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS frames (
                frame_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                zone TEXT NOT NULL,
                caption TEXT NOT NULL DEFAULT '',
                thumbnail_path TEXT
            );

            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                frame_id TEXT NOT NULL REFERENCES frames(frame_id),
                timestamp TEXT NOT NULL,
                object_type TEXT NOT NULL,
                track_id TEXT NOT NULL,
                attributes TEXT NOT NULL,
                confidence REAL NOT NULL,
                source TEXT NOT NULL,
                zone TEXT NOT NULL DEFAULT 'unknown',
                event_type TEXT NOT NULL DEFAULT 'observation'
            );

            CREATE TABLE IF NOT EXISTS telemetry (
                frame_id TEXT PRIMARY KEY REFERENCES frames(frame_id),
                timestamp TEXT NOT NULL,
                zone TEXT NOT NULL,
                latitude REAL,
                longitude REAL,
                altitude_m REAL NOT NULL,
                battery_percent REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                severity TEXT NOT NULL,
                zone TEXT NOT NULL,
                reason TEXT NOT NULL,
                frame_ids TEXT NOT NULL,
                rule TEXT NOT NULL DEFAULT 'unknown',
                track_id TEXT NOT NULL DEFAULT 'unknown'
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS frame_search USING fts5(
                frame_id UNINDEXED,
                caption,
                attributes
            );
            """
        )
        frame_columns = {
            row["name"]
            for row in self.connection.execute("PRAGMA table_info(frames)")
        }
        if "thumbnail_path" not in frame_columns:
            self.connection.execute("ALTER TABLE frames ADD COLUMN thumbnail_path TEXT")
        alert_columns = {
            row["name"] for row in self.connection.execute("PRAGMA table_info(alerts)")
        }
        if "rule" not in alert_columns:
            self.connection.execute(
                "ALTER TABLE alerts ADD COLUMN rule TEXT NOT NULL DEFAULT 'unknown'"
            )
        if "track_id" not in alert_columns:
            self.connection.execute(
                "ALTER TABLE alerts ADD COLUMN track_id TEXT NOT NULL DEFAULT 'unknown'"
            )
        event_columns = {
            row["name"] for row in self.connection.execute("PRAGMA table_info(events)")
        }
        if "zone" not in event_columns:
            self.connection.execute(
                "ALTER TABLE events ADD COLUMN zone TEXT NOT NULL DEFAULT 'unknown'"
            )
            self.connection.execute(
                """
                UPDATE events
                SET zone = COALESCE(
                    (SELECT frames.zone FROM frames WHERE frames.frame_id = events.frame_id),
                    'unknown'
                )
                """
            )
        if "event_type" not in event_columns:
            self.connection.execute(
                "ALTER TABLE events ADD COLUMN event_type TEXT NOT NULL "
                "DEFAULT 'observation'"
            )
        self.connection.commit()

    def add_frame(
        self,
        frame_id: str,
        timestamp: str,
        zone: str,
        caption: str = "",
        thumbnail_path: str | None = None,
    ) -> None:
        """Insert or update a frame and keep its searchable caption indexed."""
        self.connection.execute(
            """
            INSERT INTO frames (
                frame_id, timestamp, zone, caption, thumbnail_path
            )
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(frame_id) DO UPDATE SET
                timestamp = excluded.timestamp,
                zone = excluded.zone,
                caption = excluded.caption,
                thumbnail_path = excluded.thumbnail_path
            """,
            (
                frame_id,
                _normalize_timestamp(timestamp),
                zone,
                caption,
                thumbnail_path,
            ),
        )
        self._refresh_frame_search(frame_id)
        self.connection.commit()

    def add_event(self, event: Event) -> None:
        """Save an observation and update the frame's searchable attributes."""
        self.connection.execute(
            """
            INSERT INTO events (
                frame_id, timestamp, object_type, track_id, attributes, confidence,
                source, zone, event_type
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event.frame_id,
                _normalize_timestamp(event.timestamp),
                event.object_type,
                event.track_id,
                json.dumps(event.attributes, sort_keys=True),
                event.confidence,
                event.source,
                event.zone,
                event.event_type,
            ),
        )
        self._refresh_frame_search(event.frame_id)
        self.connection.commit()

    def add_telemetry(self, frame_id: str, telemetry: Telemetry) -> None:
        """Save telemetry associated with a frame."""
        self.connection.execute(
            """
            INSERT INTO telemetry (
                frame_id, timestamp, zone, latitude, longitude, altitude_m,
                battery_percent
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(frame_id) DO UPDATE SET
                timestamp = excluded.timestamp,
                zone = excluded.zone,
                latitude = excluded.latitude,
                longitude = excluded.longitude,
                altitude_m = excluded.altitude_m,
                battery_percent = excluded.battery_percent
            """,
            (
                frame_id,
                _normalize_timestamp(telemetry.timestamp),
                telemetry.zone,
                telemetry.latitude,
                telemetry.longitude,
                telemetry.altitude_m,
                telemetry.battery_percent,
            ),
        )
        self.connection.commit()

    def add_alert(self, alert: Alert) -> None:
        """Persist one alert produced by the deterministic rules engine."""
        self.connection.execute(
            """
            INSERT INTO alerts (
                timestamp, severity, zone, reason, frame_ids, rule, track_id
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                _normalize_timestamp(alert.timestamp),
                alert.severity,
                alert.zone,
                alert.reason,
                json.dumps(alert.frame_ids),
                alert.rule,
                alert.track_id,
            ),
        )
        self.connection.commit()

    def query_alerts(self) -> list[dict[str, Any]]:
        """Return persisted alerts in chronological order."""
        rows = self.connection.execute(
            """
            SELECT id, timestamp, severity, zone, reason, frame_ids, rule, track_id
            FROM alerts
            ORDER BY timestamp, id
            """
        ).fetchall()
        results = [dict(row) for row in rows]
        for result in results:
            result["frame_ids"] = json.loads(result["frame_ids"])
        return results

    def _refresh_frame_search(self, frame_id: str) -> None:
        """Rebuild one FTS row from its frame caption and event attributes."""
        frame = self.connection.execute(
            "SELECT caption FROM frames WHERE frame_id = ?", (frame_id,)
        ).fetchone()
        if frame is None:
            raise ValueError(f"Frame {frame_id!r} must be saved before its events.")

        attribute_rows = self.connection.execute(
            "SELECT attributes FROM events WHERE frame_id = ?", (frame_id,)
        ).fetchall()
        attributes = " ".join(row["attributes"] for row in attribute_rows)
        self.connection.execute(
            "DELETE FROM frame_search WHERE frame_id = ?", (frame_id,)
        )
        self.connection.execute(
            "INSERT INTO frame_search (frame_id, caption, attributes) VALUES (?, ?, ?)",
            (frame_id, frame["caption"], attributes),
        )

    def query_frames(
        self,
        start_time: str | None = None,
        end_time: str | None = None,
        object_type: str | None = None,
        zone: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return frames matching optional time, object, and zone filters."""
        conditions: list[str] = []
        parameters: list[Any] = []

        if start_time is not None:
            conditions.append("f.timestamp >= ?")
            parameters.append(_normalize_timestamp(start_time))
        if end_time is not None:
            conditions.append("f.timestamp <= ?")
            parameters.append(_normalize_timestamp(end_time))
        if zone is not None:
            conditions.append(
                "(f.zone = ? OR EXISTS (SELECT 1 FROM events e "
                "WHERE e.frame_id = f.frame_id AND e.zone = ?))"
            )
            parameters.extend((zone, zone))
        if object_type is not None:
            conditions.append(
                "EXISTS (SELECT 1 FROM events e WHERE e.frame_id = f.frame_id "
                "AND e.object_type = ?)"
            )
            parameters.append(object_type)

        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        rows = self.connection.execute(
            f"""
            SELECT f.frame_id, f.timestamp, f.zone, f.caption, f.thumbnail_path
            FROM frames f
            {where_clause}
            ORDER BY f.timestamp, f.frame_id
            """,
            parameters,
        ).fetchall()
        return [dict(row) for row in rows]

    def query_events(
        self,
        start_time: str | None = None,
        end_time: str | None = None,
        object_type: str | None = None,
        zone: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return event records matching optional time, object, and zone filters."""
        conditions: list[str] = []
        parameters: list[Any] = []
        if start_time is not None:
            conditions.append("e.timestamp >= ?")
            parameters.append(_normalize_timestamp(start_time))
        if end_time is not None:
            conditions.append("e.timestamp <= ?")
            parameters.append(_normalize_timestamp(end_time))
        if object_type is not None:
            conditions.append("e.object_type = ?")
            parameters.append(object_type)
        if zone is not None:
            conditions.append("e.zone = ?")
            parameters.append(zone)

        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        rows = self.connection.execute(
            f"""
            SELECT
                e.id, e.frame_id, e.timestamp, e.object_type, e.track_id,
                e.attributes, e.confidence, e.source, e.event_type, e.zone
            FROM events e
            JOIN frames f ON f.frame_id = e.frame_id
            {where_clause}
            ORDER BY e.timestamp, e.id
            """,
            parameters,
        ).fetchall()
        results = [dict(row) for row in rows]
        for result in results:
            result["attributes"] = json.loads(result["attributes"])
        return results

    def query_events_by_object(self, object_type: str) -> list[dict[str, Any]]:
        """Return all observations for an object type, such as every truck event."""
        return self.query_events(object_type=object_type)

    def search_frames(self, search_text: str) -> list[dict[str, Any]]:
        """Find frames whose captions or event attributes match an FTS5 query."""
        rows = self.connection.execute(
            """
            SELECT DISTINCT
                f.frame_id, f.timestamp, f.zone, f.caption, f.thumbnail_path
            FROM frame_search s
            JOIN frames f ON f.frame_id = s.frame_id
            WHERE frame_search MATCH ?
            ORDER BY f.timestamp, f.frame_id
            """,
            (search_text,),
        ).fetchall()
        return [dict(row) for row in rows]
