"""SQLite storage (PRD 6.4 rule 3, 7.1). Shared by the web service and the model service.

WAL mode, a 5 s busy timeout and short write transactions. Every connection is opened per use;
no connection is shared between threads.
"""

from contextlib import contextmanager
from datetime import datetime
import json
import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS categories (
    name TEXT PRIMARY KEY,
    builtin INTEGER NOT NULL DEFAULT 0,
    enabled INTEGER NOT NULL DEFAULT 1,
    min_size INTEGER NOT NULL,
    max_size INTEGER NOT NULL,
    seam_radius INTEGER NOT NULL,
    a_prompt TEXT NOT NULL,
    b_prompt TEXT NOT NULL,
    scene TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS class_tables (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    names TEXT NOT NULL,                 -- JSON list, index = class id
    builtin INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS libraries (
    -- AUTOINCREMENT: a deleted library's id is never given to a new one, so tasks that name it
    -- keep meaning the old one (their default class table is a snapshot, see jobs.submit).
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    kind TEXT NOT NULL CHECK (kind IN ('server', 'upload')),
    format TEXT NOT NULL CHECK (format IN ('yolo', 'labelme')),
    root TEXT NOT NULL,
    subdirs TEXT NOT NULL DEFAULT '[]',
    class_table TEXT,                    -- JSON {id: name} given at registration (F-LIB-1)
    aliases TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL CHECK (status IN ('scanning', 'ready', 'failed')),
    error TEXT,
    counts TEXT NOT NULL DEFAULT '{}',   -- defects per class
    report TEXT,                         -- last scan report without the problem list
    problems TEXT NOT NULL DEFAULT '[]',
    enabled INTEGER NOT NULL DEFAULT 1,
    bytes INTEGER NOT NULL DEFAULT 0,    -- uploaded library files (kind 'upload'), F-DATA-2
    cache_bytes INTEGER NOT NULL DEFAULT 0,   -- library_index/<id>, measured after each scan
    created_at TEXT NOT NULL,
    scanned_at TEXT
);
CREATE TABLE IF NOT EXISTS scans (       -- F-LIB-3, F-IMP-2: run one after another
    id INTEGER PRIMARY KEY,
    library_id INTEGER NOT NULL REFERENCES libraries(id),
    only TEXT,                           -- JSON list of new files, or NULL for a full scan
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'done', 'failed')),
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS uploads (     -- backgrounds uploaded but not yet in a task (F-BG-4)
    -- AUTOINCREMENT: a row taken out by a submit or a clean-up can be put back with its id.
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session TEXT NOT NULL,
    path TEXT NOT NULL,
    name TEXT NOT NULL,
    size INTEGER NOT NULL,
    width INTEGER,
    height INTEGER,
    error TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS imports (     -- F-IMP-1..4: checked batches waiting for a decision
    id INTEGER PRIMARY KEY,
    session TEXT NOT NULL,
    library_id INTEGER,
    library_name TEXT,
    format TEXT NOT NULL,
    category TEXT NOT NULL,
    class_id INTEGER,
    aliases TEXT NOT NULL DEFAULT '{}',
    folder TEXT NOT NULL,
    source TEXT,                         -- server folder read in place (F-IMP-9); folder is '' then
    summary TEXT,
    problems TEXT,
    status TEXT NOT NULL CHECK (status IN ('checked', 'importing', 'imported', 'discarded')),
    added TEXT,
    bytes INTEGER NOT NULL DEFAULT 0,    -- size of the checked folder (F-DATA-2, F-DATA-4)
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY,
    session TEXT NOT NULL,
    name TEXT,                           -- display only, never a file name or a queue key
    submitter TEXT NOT NULL DEFAULT '',
    method TEXT NOT NULL,
    category TEXT NOT NULL,
    config TEXT NOT NULL,                -- the job dict of defectgen.tasks, with inputs
    library_ids TEXT NOT NULL DEFAULT '[]',
    -- preparing: inserted, backgrounds still being moved in; the model service never claims it.
    status TEXT NOT NULL CHECK (status IN ('preparing', 'queued', 'running', 'done', 'failed', 'cancelled')),
    queue_order REAL NOT NULL,
    cancel_requested INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    images INTEGER NOT NULL,
    total INTEGER NOT NULL,
    estimate_s REAL NOT NULL,
    plan TEXT,                           -- plan without its items (they are rows of items)
    input_bytes INTEGER NOT NULL DEFAULT 0,   -- inputs/ and plan_crops/ (F-DATA-2); items.bytes has the rest
    crop_bytes INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    cleaned_at TEXT
);
CREATE TABLE IF NOT EXISTS items (
    job_id INTEGER NOT NULL REFERENCES jobs(id),
    seq INTEGER NOT NULL,
    name TEXT NOT NULL,
    plan TEXT NOT NULL,                  -- the plan item (F-JOB-12)
    status TEXT NOT NULL CHECK (status IN ('pending', 'running', 'ok', 'failed')),
    reason TEXT,
    record TEXT,                         -- manifest record (7.4) once finished
    review TEXT NOT NULL DEFAULT 'unreviewed' CHECK (review IN ('unreviewed', 'keep', 'reject')),
    review_reason TEXT,
    reviewed_at TEXT,
    flagged INTEGER NOT NULL DEFAULT 0,
    seconds REAL,
    bytes INTEGER NOT NULL DEFAULT 0,    -- image, label and preview of this item (F-DATA-2)
    finished_at TEXT,
    PRIMARY KEY (job_id, seq),
    UNIQUE (job_id, name)
);
CREATE INDEX IF NOT EXISTS items_status ON items (job_id, status);
CREATE TABLE IF NOT EXISTS exports (     -- F-EXP-10
    -- AUTOINCREMENT: the id is part of the package name; a record dropped before it wrote
    -- anything must not give its id to another export.
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id INTEGER NOT NULL REFERENCES jobs(id),
    created_at TEXT NOT NULL,
    finished_at TEXT,
    mode TEXT NOT NULL CHECK (mode IN ('download', 'server')),
    format TEXT NOT NULL,
    count INTEGER NOT NULL,                -- images
    files INTEGER,                       -- files in the package (F-EXP-6)
    path TEXT,
    status TEXT NOT NULL CHECK (status IN ('running', 'done', 'interrupted')),
    error TEXT
);
CREATE TABLE IF NOT EXISTS cleanups (    -- F-DATA-3, F-DATA-4: one row per clean-up
    id INTEGER PRIMARY KEY,
    kind TEXT NOT NULL CHECK (kind IN ('jobs', 'uploads')),
    created_at TEXT NOT NULL,
    finished_at TEXT,
    jobs TEXT NOT NULL DEFAULT '[]',     -- task ids
    freed INTEGER NOT NULL DEFAULT 0,
    leftovers TEXT NOT NULL DEFAULT '[]',   -- paths that could not be deleted (.nfs files)
    pending TEXT,                        -- uploads: the rows taken out, until each is settled
    status TEXT NOT NULL CHECK (status IN ('running', 'done', 'interrupted'))
);
CREATE TABLE IF NOT EXISTS admin_sessions (
    token TEXT PRIMARY KEY,
    expires_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS service (     -- the model service (6.1); one row
    id INTEGER PRIMARY KEY CHECK (id = 1),
    -- stopped, starting, running, stopping, error. 'stopped' only once the process has exited and
    -- left the GPU's compute process list (F-ADM-7); the web service's monitor decides that.
    status TEXT NOT NULL DEFAULT 'stopped',
    pid INTEGER,
    pid_start TEXT,                      -- /proc start time of pid: guards against a reused PID (F-ADM-12)
    cmdline TEXT,
    own_session INTEGER NOT NULL DEFAULT 0,   -- started by the web service in its own session
    gpu_uuid TEXT,
    gpu_label TEXT,
    exit_status TEXT,                    -- what the process reported on its way out: 'stopped' or 'error'
    forced_at TEXT,                      -- a forced stop is under way (F-ADM-11, F-ADM-12)
    fake INTEGER NOT NULL DEFAULT 0,
    started_at TEXT,
    heartbeat_at TEXT,
    job_id INTEGER,
    step TEXT,
    step_started_at TEXT,
    stop_request TEXT,                   -- NULL, 'after_item' or 'after_job' (F-ADM-5, F-ADM-6)
    message TEXT
);
INSERT OR IGNORE INTO service (id) VALUES (1);
"""


def now():
    return datetime.now().isoformat(timespec="seconds")


def dumps(value):
    return json.dumps(value, ensure_ascii=False)


def loads(text, default=None):
    return default if text is None else json.loads(text)


class Database:
    def __init__(self, path):
        self.path = str(path)

    def connect(self):
        connection = sqlite3.connect(self.path, timeout=5, isolation_level=None, check_same_thread=False)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 5000")
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def init(self):
        with self.connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(SCHEMA)
        # Both processes can start together. Check under the same lock as ALTER TABLE.
        # Old jobs keep their original data and get a display name on read.
        with self.write() as connection:
            if "name" not in {row["name"] for row in connection.execute("PRAGMA table_info(jobs)")}:
                connection.execute("ALTER TABLE jobs ADD COLUMN name TEXT")
            if "source" not in {row["name"] for row in connection.execute("PRAGMA table_info(imports)")}:
                connection.execute("ALTER TABLE imports ADD COLUMN source TEXT")   # server folder read in place

    @contextmanager
    def read(self):
        """A connection for reads in autocommit mode: each statement is its own short transaction."""
        connection = self.connect()
        try:
            yield connection
        finally:
            connection.close()

    @contextmanager
    def write(self):
        """One short write transaction (BEGIN IMMEDIATE takes the write lock at once)."""
        connection = self.connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            try:
                yield connection
            except BaseException:
                connection.execute("ROLLBACK")
                raise
            connection.execute("COMMIT")
        finally:
            connection.close()

    def one(self, sql, *args):
        with self.read() as connection:
            return connection.execute(sql, args).fetchone()

    def all(self, sql, *args):
        with self.read() as connection:
            return connection.execute(sql, args).fetchall()
