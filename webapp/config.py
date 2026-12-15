"""Settings of the platform (PRD 7.1, 8.2). Read from a JSON file named by DEFECTGEN_CONFIG, with
environment variables taking precedence. Nothing here is a secret: the admin password lives in an
environment variable or in a file with mode 600 (PRD 3), never in the repository.
"""

from dataclasses import dataclass, field
import json
import os
from pathlib import Path

GB = 1024 ** 3


@dataclass
class Config:
    data_root: Path                       # <DATA_ROOT> on /data02 (7.1)
    db_path: Path                         # SQLite on a local disk, never on NFS (6.4 rule 3)
    export_root: Path = None              # Shared export root (F-EXP-3); None disables saving to the server
    read_roots: list = field(default_factory=list)   # Server folders that may be registered or read (F-LIB-2)
    admin_password_file: Path = None
    port: int = 28765
    upload_limit: int = 20 * GB           # One upload, unpacked (8.2)
    long_task_seconds: int = 3600         # F-JOB-10: ask again above this estimate
    stuck_seconds: int = 300              # F-ADM-3
    heartbeat_timeout: int = 30           # F-ADM-8
    builtin_libraries: list = field(default_factory=list)   # [{name, root, format, subdirs}] (F-LIB-4)
    start_threshold_gb: float = 31.0      # F-ADM-2: warn below this much free GPU memory (M1, 9.3)
    start_timeout: int = 300              # F-ADM-4
    kill_after: int = 30                  # F-ADM-12: SIGTERM, then SIGKILL after this many seconds
    idle_stop_minutes: int = 0            # F-ADM-10: 0 = never
    disk_warn_gb: float = 50.0            # F-DATA-2
    worker_args: list = field(default_factory=list)   # extra arguments, e.g. ["--fake"] on a dev box
    model_dir: Path = None                # FLUX.1-Fill-dev folder (PRD 8.2); None = defectgen.pipeline's default
    source: Path = None                   # the configuration file, passed on to the model service

    @property
    def jobs_dir(self):
        return self.data_root / "jobs"

    @property
    def uploads_dir(self):
        return self.data_root / "uploads"

    @property
    def libraries_dir(self):
        return self.data_root / "libraries"

    @property
    def index_dir(self):
        return self.data_root / "library_index"

    @property
    def logs_dir(self):
        return self.data_root / "logs"

    def admin_password(self):
        """The admin password, or None when none is configured (then nobody can log in)."""
        password = os.environ.get("DEFECTGEN_ADMIN_PASSWORD")
        if password:
            return password
        if self.admin_password_file and Path(self.admin_password_file).is_file():
            path = Path(self.admin_password_file)
            if path.stat().st_mode & 0o077:
                raise PermissionError(f"{path} 的权限必须是 600")
            return path.read_text(encoding="utf-8").strip() or None
        return None

    def ensure_dirs(self):
        for folder in (self.jobs_dir, self.uploads_dir, self.libraries_dir, self.index_dir, self.logs_dir):
            folder.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock_dir.mkdir(exist_ok=True)

    @property
    def lock_dir(self):
        """Cache lock files (defectgen.library.LOCK_DIR): on the local disk, like the database."""
        return self.db_path.parent / "locks"


XC_SURFACE = {"name": "XC_Surface", "root": "/data01/XXC/XC-CB2.0/XC_Surface/Yolo", "format": "yolo",
              "subdirs": ["train"]}


def load(path=None):
    values = {}
    path = path or os.environ.get("DEFECTGEN_CONFIG")
    if path:
        values = json.loads(Path(path).read_text(encoding="utf-8"))
    for key, variable in (("data_root", "DEFECTGEN_DATA_ROOT"), ("db_path", "DEFECTGEN_DB"),
                          ("export_root", "DEFECTGEN_EXPORT_ROOT"), ("port", "DEFECTGEN_PORT")):
        if os.environ.get(variable):
            values[key] = os.environ[variable]
    if os.environ.get("DEFECTGEN_READ_ROOTS"):
        values["read_roots"] = os.environ["DEFECTGEN_READ_ROOTS"].split(os.pathsep)
    if "data_root" not in values or "db_path" not in values:
        raise ValueError("需要配置 data_root 和 db_path（配置文件或环境变量 DEFECTGEN_DATA_ROOT、DEFECTGEN_DB）")
    values.setdefault("builtin_libraries", [XC_SURFACE])
    if path:
        values["source"] = Path(path).resolve()
    for key in ("data_root", "db_path", "export_root", "admin_password_file", "model_dir"):
        if values.get(key) is not None:
            values[key] = Path(values[key])
    values["read_roots"] = [Path(root) for root in values.get("read_roots", [])]
    if "port" in values:
        values["port"] = int(values["port"])
    return Config(**values)
