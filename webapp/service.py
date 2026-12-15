"""The model service as the web service runs and watches it (PRD 5.9, 6.1, F-ADM-1..12). No torch.

- Start: the admin picks a GPU by UUID; the web service starts `python -m webapp.worker` in its
  own session with CUDA_VISIBLE_DEVICES=<UUID> and CUDA_DEVICE_ORDER=PCI_BUS_ID (F-ADM-2). Its
  output goes to <data_root>/logs/worker.log (F-ADM-9).
- Identity: the row keeps the PID, the PID's start time from /proc and its command line. A PID
  whose start time differs is another process that reused the number, and is never signalled
  (F-ADM-12).
- Stopped means gone: the status becomes 'stopped' only after every process of the service
  has exited and none of them is in nvidia-smi's compute process list any more (F-ADM-7). The
  worker only reports how it left (exit_status, message); the monitor here makes the change.
- The monitor (check, every 5 s in the web service) also turns a lost heartbeat, a process
  that died, or a start that took too long into 'error' and fails the task in hand (F-ADM-4,
  F-ADM-8). The web service may restart while the model service keeps running: everything
  it needs is in the database and /proc (6.1).
"""

from datetime import datetime
import os
from pathlib import Path
import pwd
import signal
import subprocess
import sys
import threading
import time

from .catalog import UserError
from .db import now

STOP_MODES = ("after_item", "after_job")    # F-ADM-6, F-ADM-5
LIVE = ("starting", "running", "stopping")
REPO = Path(__file__).resolve().parents[1]
WORKER_MODULE = "webapp.worker"
MiB = 1024 ** 2

_children = {}          # pid -> Popen of services this web process started, reaped by check()
_children_lock = threading.Lock()


# ---------------------------------------------------------------- processes (/proc, Linux)

def proc_info(pid):
    """state, session id, start time (clock ticks since boot), owner uid and command line of a
    process, or None when there is none."""
    if not pid:
        return None
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        uid = os.stat(f"/proc/{pid}").st_uid
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return None
    fields = stat[stat.rindex(")") + 2:].split()   # the command name may hold spaces and brackets
    return {"state": fields[0], "session": int(fields[3]), "start": fields[19], "uid": uid,
            "cmdline": cmdline.replace(b"\0", b" ").decode(errors="replace").strip()}


def _running(info):
    return info is not None and info["state"] not in ("Z", "X")


def pid_alive(pid):
    return _running(proc_info(pid))


def own_identity():
    info = proc_info(os.getpid())
    return info["start"], info["cmdline"]


def _is_recorded(row, info):
    return _running(info) and (row["pid_start"] is None or info["start"] == row["pid_start"])


def service_pids(row):
    """The live processes of the service: the recorded one, if it is still the same process, and
    with its own session every process left in that session (its children). A child counts only
    if it belongs to this account and started no earlier than the service did."""
    pid = row["pid"]
    if not pid:
        return set()
    info = proc_info(pid)
    if _is_recorded(row, info):
        pids = {pid}
    elif _running(info) and info["session"] == pid:
        return set()   # the PID now leads another session: its members are not ours (F-ADM-12)
    else:
        pids = set()
    if row["own_session"] and row["pid_start"]:
        for entry in Path("/proc").iterdir():
            if entry.name.isdigit() and int(entry.name) != pid:
                info = proc_info(int(entry.name))
                if _running(info) and info["session"] == pid and info["uid"] == os.getuid() \
                        and int(info["start"]) >= int(row["pid_start"]):
                    pids.add(int(entry.name))
    return pids


def _reap():
    with _children_lock:
        for pid, process in list(_children.items()):
            if process.poll() is not None:
                del _children[pid]


def _user(uid):
    try:
        return pwd.getpwuid(uid).pw_name
    except KeyError:
        return str(uid)


# ---------------------------------------------------------------- GPUs (F-ADM-1)

def _nvidia_smi(query):
    output = subprocess.run(["nvidia-smi", query, "--format=csv,noheader,nounits"], capture_output=True,
                            text=True, timeout=20, check=True).stdout
    return [[cell.strip() for cell in line.split(",")] for line in output.splitlines() if line.strip()]


def _number(text):
    try:
        return float(text)
    except ValueError:
        return None


def compute_apps():
    """[(pid, gpu uuid, MiB)] from nvidia-smi: [] on a machine without nvidia-smi, None when it is
    there but did not answer (then nobody can tell whether the GPU is free yet)."""
    try:
        rows = _nvidia_smi("--query-compute-apps=pid,gpu_uuid,used_memory")
    except FileNotFoundError:
        return []
    except (OSError, subprocess.SubprocessError):
        return None
    return [(int(pid), uuid, _number(used)) for pid, uuid, used in rows if pid.isdigit()]


FAKE_GPU = {"index": 0, "uuid": "GPU-fake", "name": "无显卡（假模型服务）", "used_mib": 0.0, "free_mib": 0.0,
            "total_mib": 0.0, "utilization": None, "processes": []}


def gpus(db=None, config=None):
    """Every GPU with its memory, load and the owners of its compute processes. A machine without
    nvidia-smi that runs the fake model service gets one stand-in card to start it on."""
    try:
        rows = _nvidia_smi("--query-gpu=index,uuid,name,memory.used,memory.free,memory.total,utilization.gpu")
    except FileNotFoundError:
        if config is not None and "--fake" in config.worker_args:
            return [dict(FAKE_GPU, free_mib=config.start_threshold_gb * 1024)]
        raise UserError("这台机器上没有 nvidia-smi") from None
    except (OSError, subprocess.SubprocessError) as error:
        raise UserError(f"nvidia-smi 查询失败：{error}") from None
    ours = service_pids(db.one("SELECT * FROM service WHERE id = 1")) if db else set()
    apps = compute_apps() or []
    result = []
    for index, uuid, name, used, free, total, load in rows:
        processes = []
        for pid, app_uuid, mib in apps:
            if app_uuid == uuid:
                info = proc_info(pid)
                processes.append({"pid": pid, "user": _user(info["uid"]) if info else "?",
                                  "used_mib": mib, "ours": pid in ours})
        result.append({"index": int(index), "uuid": uuid, "name": name, "used_mib": _number(used),
                       "free_mib": _number(free), "total_mib": _number(total), "utilization": _number(load),
                       "processes": processes})
    return result


# ---------------------------------------------------------------- status

def _age(stamp):
    return None if not stamp else (datetime.now() - datetime.fromisoformat(stamp)).total_seconds()


def status(db, config):
    row = db.one("SELECT * FROM service WHERE id = 1")
    data = {key: row[key] for key in row.keys()}
    data["heartbeat_age_s"] = _age(row["heartbeat_at"])
    data["step_age_s"] = _age(row["step_started_at"])
    data["started_age_s"] = _age(row["started_at"])
    data["stuck"] = bool(row["status"] in ("running", "stopping") and row["job_id"] and data["step_age_s"]
                         and data["step_age_s"] > config.stuck_seconds)
    data["process_left"] = row["status"] == "error" and bool(service_pids(row))
    data["threshold_gb"], data["stuck_seconds"] = config.start_threshold_gb, config.stuck_seconds
    return data


def log_tail(config, lines=50):
    path = config.logs_dir / "worker.log"
    if not path.is_file():
        return ""
    with open(path, "rb") as stream:
        stream.seek(0, os.SEEK_END)
        stream.seek(max(0, stream.tell() - 512 * 1024))
        text = stream.read().decode("utf-8", errors="replace")
    return "\n".join(text.splitlines()[-lines:])


# ---------------------------------------------------------------- start (F-ADM-2, F-ADM-4)

def start(db, config, gpu_uuid, confirm=False):
    """Start the model service on one GPU. Returns {"warning": ...} instead when the GPU has
    less free memory than the threshold and the admin has not confirmed yet."""
    gpu = next((entry for entry in gpus(db, config) if entry["uuid"] == gpu_uuid), None)
    if gpu is None:
        raise UserError("没有这张显卡")
    free_gb = (gpu["free_mib"] or 0) / 1024
    if free_gb < config.start_threshold_gb and not confirm:
        return {"warning": f"{gpu['index']} 号卡只剩 {free_gb:.1f} GB，低于 {config.start_threshold_gb:g} GB，"
                           "可能显存不足。仍要启动吗？"}
    label = f"{gpu['index']} 号卡（{gpu['name']}）"
    # nvidia-smi can take seconds: asked outside the write transaction, which then checks that
    # the row still names the same process.
    before = db.one("SELECT * FROM service WHERE id = 1")
    on_gpu = bool(before["pid"]) and before["status"] not in LIVE and _on_gpu(before)
    with db.write() as connection:
        row = connection.execute("SELECT * FROM service WHERE id = 1").fetchone()
        if row["status"] in LIVE:
            raise UserError("模型服务已经在运行、启动或停止中")
        if service_pids(row):
            raise UserError(f"上一个模型服务进程（PID {row['pid']}）还没退出，请先强制停止")
        if (row["pid"], row["pid_start"], row["status"]) != (before["pid"], before["pid_start"], before["status"]):
            raise UserError("模型服务的状态刚刚变了，请再试一次")
        if on_gpu:
            raise UserError(f"上一个模型服务进程（PID {row['pid']}）已退出，但显卡还没释放它的显存，请稍后再试")
        connection.execute(
            "UPDATE service SET status = 'starting', pid = NULL, pid_start = NULL, cmdline = NULL, own_session = 1,"
            " gpu_uuid = ?, gpu_label = ?, exit_status = NULL, forced_at = NULL, started_at = ?, heartbeat_at = NULL,"
            " job_id = NULL, step = '启动进程', step_started_at = ?, stop_request = NULL, message = NULL WHERE id = 1",
            (gpu_uuid, label, now(), now()))
    command = [sys.executable, "-u", "-m", WORKER_MODULE]
    if config.source:
        command += ["--config", str(config.source)]
    command += [str(argument) for argument in config.worker_args]
    # PRD 8.2: the weights are read offline from the configured folder, never fetched.
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu_uuid, CUDA_DEVICE_ORDER="PCI_BUS_ID",
                       PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1")
    if config.model_dir:
        environment["DEFECTGEN_FLUX_FILL"] = str(config.model_dir)
    config.logs_dir.mkdir(parents=True, exist_ok=True)
    with open(config.logs_dir / "worker.log", "ab") as log:
        log.write(f"\n===== {now()} 启动模型服务：{label} {gpu_uuid}\n".encode())
        log.flush()
        try:
            process = subprocess.Popen(command, cwd=REPO, env=environment, stdin=subprocess.DEVNULL, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as error:
            with db.write() as connection:
                connection.execute("UPDATE service SET status = 'error', step = NULL, step_started_at = NULL,"
                                   " message = ? WHERE id = 1", (f"启动失败：{error}",))
            raise UserError(f"启动失败：{error}") from None
    with _children_lock:
        _children[process.pid] = process
    info = proc_info(process.pid)
    with db.write() as connection:   # The worker may have written its own row already: same values.
        connection.execute("UPDATE service SET pid = ?, pid_start = COALESCE(?, pid_start), cmdline = COALESCE(?, cmdline)"
                           " WHERE id = 1 AND status IN ('starting', 'running') AND (pid IS NULL OR pid = ?)",
                           (process.pid, info and info["start"], info and info["cmdline"], process.pid))
    return {"pid": process.pid}


# ---------------------------------------------------------------- stop (F-ADM-5, 6, 11, 12)

def request_stop(db, mode):
    if mode not in STOP_MODES:
        raise UserError("停止方式只能是 after_item 或 after_job")
    with db.write() as connection:
        found = connection.execute("UPDATE service SET stop_request = ?, status = 'stopping' WHERE id = 1 AND"
                                   " status IN ('running', 'stopping') AND forced_at IS NULL", (mode,)).rowcount
    if not found:
        raise UserError("模型服务没有在运行（启动中请用“取消启动”）")


def _fail_task(connection, reason):
    """The task in hand fails, its running item goes back to pending (6.2, F-JOB-11)."""
    connection.execute("UPDATE items SET status = 'pending' WHERE status = 'running' AND job_id IN"
                       " (SELECT id FROM jobs WHERE status = 'running')")
    connection.execute("UPDATE jobs SET status = 'failed', error = ?, finished_at = ? WHERE status = 'running'",
                       (reason, now()))


def force_stop(db, config, message="已强制停止", final="stopped", task_reason="被强制停止", wait=False):
    """F-ADM-12 (and F-ADM-11, a start that timed out): check the recorded process is ours, fail
    the task in hand, SIGTERM the process group, SIGKILL after kill_after seconds. The monitor
    turns the status to `final` once the processes are gone and the GPU no longer lists them."""
    with db.write() as connection:
        row = connection.execute("SELECT * FROM service WHERE id = 1").fetchone()
        if row["status"] not in LIVE + ("error",):
            raise UserError("模型服务没有在运行")
        if row["status"] == "starting" and not row["pid"]:
            raise UserError("进程还在创建，请几秒后再试")
        pids = service_pids(row)
        info = proc_info(row["pid"])
        if row["pid"] in pids and info is not None and WORKER_MODULE not in info["cmdline"]:
            raise UserError(f"PID {row['pid']} 的命令行不是本平台的模型服务，拒绝停止")
        if row["status"] == "error" and not pids:
            raise UserError("模型服务的进程已经退出，不用强制停止，可以直接重新启动")
        connection.execute("UPDATE service SET status = 'stopping', forced_at = ?, exit_status = ?, message = ?,"
                           " stop_request = NULL WHERE id = 1", (now(), final, message))
        _fail_task(connection, task_reason)
    thread = threading.Thread(target=_terminate, args=(dict(row), config.kill_after), name="force-stop", daemon=True)
    thread.start()
    if wait:
        thread.join()


def _signal(row, pids, signum):
    if row["own_session"] and row["pid"] in pids:
        try:
            os.killpg(row["pid"], signum)   # start_new_session: the group id is the PID
        except ProcessLookupError:
            pass
    for pid in pids:
        try:
            os.kill(pid, signum)
        except ProcessLookupError:
            pass


def _terminate(row, kill_after):
    _signal(row, service_pids(row), signal.SIGTERM)
    deadline = time.monotonic() + kill_after
    while time.monotonic() < deadline:
        _reap()
        if not service_pids(row):
            return
        time.sleep(0.5)
    _signal(row, service_pids(row), signal.SIGKILL)
    for _ in range(20):
        _reap()
        if not service_pids(row):
            return
        time.sleep(0.5)


# ---------------------------------------------------------------- monitor

def check(db, config):
    """One round of the monitor. Returns True when it changed the status."""
    _reap()
    row = db.one("SELECT * FROM service WHERE id = 1")
    if row["status"] not in LIVE:
        if row["status"] == "error" and row["pid"] and not service_pids(row) and not _on_gpu(row):
            with db.write() as connection:   # the hung process left after all
                connection.execute("UPDATE service SET pid = NULL WHERE id = 1 AND pid = ? AND status = 'error'",
                                   (row["pid"],))
        return False
    if not row["pid"]:
        if row["status"] == "starting" and (_age(row["started_at"]) or 0) < 30:
            return False   # start() records the PID right after creating the process
        return _finish(db, config, row, "error", "模型服务进程没有启动")
    if not service_pids(row):
        # The process is gone. Its task fails now, whatever nvidia-smi says; only the change to
        # 'stopped' waits until the GPU no longer lists it (F-ADM-7). An error is shown at once
        # and keeps the PID until then, so a new start waits for the memory too.
        with db.write() as connection:   # only while the row still names that process
            failed = connection.execute(
                "SELECT COUNT(*) FROM jobs WHERE status = 'running' AND EXISTS (SELECT 1 FROM service"
                " WHERE id = 1 AND pid = ? AND pid_start IS ? AND status = ?)",
                (row["pid"], row["pid_start"], row["status"])).fetchone()[0]
            if failed:
                _fail_task(connection, "模型服务异常退出")
        if row["exit_status"] == "stopped":
            if _on_gpu(row):
                return bool(failed)
            return _finish(db, config, row, "stopped", row["message"])
        if row["exit_status"]:
            return _finish(db, config, row, "error", row["message"], keep_pid=True)
        tail = log_tail(config, 50)
        what = "启动失败：进程意外退出" if row["status"] == "starting" else "模型服务进程意外退出"
        return _finish(db, config, row, "error", what + (f"。最后 50 行日志：\n{tail}" if tail else ""),
                       keep_pid=True)
    if row["forced_at"]:
        if (_age(row["forced_at"]) or 0) > config.kill_after + 10:   # e.g. the web service restarted meanwhile
            _signal(row, service_pids(row), signal.SIGKILL)
        return False
    heartbeat = _age(row["heartbeat_at"])
    if row["status"] == "starting" and (_age(row["started_at"]) or 0) > config.start_timeout:
        force_stop(db, config, f"启动超时（超过 {config.start_timeout} 秒）", final="error")
        return True
    if heartbeat is None:
        return False   # before the first heartbeat only the start timeout counts (F-ADM-8)
    if heartbeat > config.heartbeat_timeout:
        with db.write() as connection:
            changed = connection.execute(
                "UPDATE service SET status = 'error', message = ?, job_id = NULL, step = NULL, step_started_at = NULL"
                " WHERE id = 1 AND pid = ? AND status IN ('starting', 'running', 'stopping') AND forced_at IS NULL",
                (f"超过 {config.heartbeat_timeout} 秒没有心跳，进程可能卡死，可以强制停止", row["pid"])).rowcount
            if changed:
                _fail_task(connection, "模型服务异常退出")
        return bool(changed)
    return False


def _on_gpu(row):
    """Whether the GPU still lists the exited service (F-ADM-7). Unknown counts as yes: wait for
    the next round rather than call the memory free. A listed PID that now belongs to a newer
    process is not ours."""
    apps = compute_apps()
    if apps is None:
        return True
    for pid, _, _ in apps:
        if pid == row["pid"]:
            info = proc_info(pid)
            return not (_running(info) and row["pid_start"] and info["start"] != row["pid_start"])
    return False


def _finish(db, config, row, final, message, keep_pid=False):
    with db.write() as connection:
        changed = connection.execute(
            "UPDATE service SET status = ?, message = ?, pid = CASE WHEN ? THEN pid END, job_id = NULL, step = NULL,"
            " step_started_at = NULL, stop_request = NULL, forced_at = NULL WHERE id = 1 AND pid IS ? AND status = ?",
            (final, message, int(keep_pid), row["pid"], row["status"])).rowcount
        if changed:   # No process is left: a task still marked running would never move again.
            _fail_task(connection, "模型服务异常退出")
    return bool(changed)
