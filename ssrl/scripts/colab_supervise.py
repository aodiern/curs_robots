"""Держит обучение SSRL запущенным при обрыве связи с вкладкой Colab.

Процесс go1_train.py запускается в отдельной сессии: SIGHUP и один
Interrupt его не убивают. Чекпоинт — абсолютный путь, не каталог Hydra.
При падении процесс поднимается с последнего ms_epoch_*.pkl. Копия на
Google Диск делается отдельно и при ошибке сети обучение не останавливает.
"""
import argparse
import datetime
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUN = 'ssrl_colab'


def epoch_of(path: Path) -> int:
    return int(path.stem.split('_')[-1])


def latest_ckpt(ckpt: Path):
    files = sorted(ckpt.glob('ms_epoch_*.pkl'))
    return files[-1] if files else None


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    else:
        return True


def path_ok(path: Path, timeout=15) -> bool:
    """Проверка каталога с таймаутом: зависший FUSE Диска не блокирует обучение."""
    if os.name != 'posix':
        return path.exists()
    try:
        result = subprocess.run(
            [sys.executable, '-c',
             'import os, sys; sys.exit(0 if os.path.isdir(sys.argv[1]) else 1)',
             str(path)],
            timeout=timeout,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        print(f'диск не отвечает ({exc}), бэкап пропущен', flush=True)
        return False
    return result.returncode == 0


def ignore_hup():
    if hasattr(signal, 'SIGHUP'):
        signal.signal(signal.SIGHUP, signal.SIG_IGN)


def start_process(cmd, log_path: Path, env):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_f = open(log_path, 'ab', buffering=0)
    stamp = datetime.datetime.now().isoformat(timespec='seconds')
    log_f.write(f'\n--- start {stamp} ---\n'.encode())
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO),
        env=env,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    proc._log = log_f
    return proc


def terminate(proc):
    if proc is None or proc.poll() is not None:
        return
    if os.name == 'posix':
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except OSError:
            proc.terminate()
    else:
        proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        if os.name == 'posix':
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                proc.kill()
        else:
            proc.kill()


def backup_once(ckpt: Path, dest_dir: Path, run: str):
    try:
        if not any(ckpt.glob('ms_epoch_*.pkl')):
            return
        if os.name == 'posix' and not path_ok(Path('/content/drive/MyDrive')):
            return
        dest_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.datetime.now().strftime('%m%d-%H%M')
        archive = Path(tempfile.gettempdir()) / f'{run}_{stamp}'
        shutil.make_archive(str(archive), 'zip', ckpt)
        zip_path = archive.with_suffix('.zip')
        target = dest_dir / f'{run}_{stamp}.zip'
        if os.name == 'posix':
            subprocess.run(
                ['cp', '-f', str(zip_path), str(target)],
                timeout=180,
                check=False,
            )
        else:
            shutil.copy(zip_path, target)
        print(f'backup: {target}', flush=True)
    except Exception as exc:
        print(f'backup пропущен: {exc}', flush=True)


def restore_from_drive(ckpt: Path, dest_dir: Path, run: str):
    if latest_ckpt(ckpt) is not None:
        return
    if not path_ok(dest_dir):
        return
    zips = sorted(dest_dir.glob(f'{run}_*.zip'))
    if not zips:
        return
    print(f'локального чекпоинта нет, распаковываю {zips[-1]}', flush=True)
    ckpt.mkdir(parents=True, exist_ok=True)
    shutil.unpack_archive(zips[-1], ckpt)


# Эти ключи задаёт супервизор: имя опыта, каталог и точка продолжения.
OWNED_PREFIXES = (
    'run_name=',
    'ssrl.checkpoint_dir=',
    'ssrl.start_epoch=',
    'ssrl.init_ms_path=',
)


def study_overrides_text(extra):
    kept = [item for item in extra if not item.startswith(OWNED_PREFIXES)]
    return '\n'.join(kept) + ('\n' if kept else '')


def check_study_overrides(ckpt: Path, extra, from_scratch: bool) -> bool:
    """False, если в каталоге уже лежит опыт с другими параметрами."""
    path = ckpt / 'study_overrides.txt'
    new = study_overrides_text(extra)
    ckpt.mkdir(parents=True, exist_ok=True)
    if path.exists() and not from_scratch:
        old = path.read_text(encoding='utf-8')
        if old != new:
            print('Параметры не совпадают с чекпоинтом в', ckpt, flush=True)
            print('Было:', flush=True)
            print(old or '(значения go1.yaml)', flush=True)
            print('Стало:', flush=True)
            print(new or '(значения go1.yaml)', flush=True)
            print('Новый набор параметров — другое имя опыта. '
                  'Тот же каталог с нуля — только --from-scratch.', flush=True)
            return False
    path.write_text(new, encoding='utf-8')
    return True


def train_command(ckpt: Path, resume, extra, run_name):
    cmd = [
        sys.executable, '-u', str(REPO / 'scripts' / 'go1_train.py'),
        'algo=ssrl',
        f'run_name={run_name}',
        'render_during_training=false',
        'wandb.log_ssrl=false',
        f'ssrl.checkpoint_dir={ckpt.as_posix()}',
    ]
    if resume is None:
        cmd.append('ssrl.start_epoch=0')
    else:
        cmd.append(f'ssrl.start_epoch={epoch_of(resume)}')
        cmd.append(f'ssrl.init_ms_path={resume.as_posix()}')
    dropped = [item for item in extra if item.startswith(OWNED_PREFIXES)]
    if dropped:
        print('пропущены, их задаёт имя опыта:', ' '.join(dropped), flush=True)
    cmd.extend(item for item in extra if item not in dropped)
    return cmd


def child_env():
    env = os.environ.copy()
    env['PYTHONUNBUFFERED'] = '1'
    env['WANDB_MODE'] = 'offline'
    env['WANDB_INIT_TIMEOUT'] = '30'
    return env


def drain(log_path: Path, offset: int) -> int:
    if not log_path.exists():
        return offset
    data = log_path.read_bytes()
    if len(data) < offset:
        offset = 0
    chunk = data[offset:].decode('utf-8', 'replace').strip()
    if chunk:
        print(chunk, flush=True)
    return len(data)


def supervise(cmd_for, ckpt: Path, log_path: Path, backup_dir, backup_every: float,
              poll_s: float = 20.0, max_same_failures: int = 3, run_name: str = None):
    if run_name is None:
        run_name = ckpt.name
    ignore_hup()
    ckpt.mkdir(parents=True, exist_ok=True)
    stop = ckpt / 'STOP'
    if stop.exists():
        stop.unlink()

    pid_path = ckpt / 'train.pid'
    proc = None
    if pid_path.exists():
        try:
            old = int(pid_path.read_text().strip())
        except ValueError:
            old = -1
        if pid_alive(old):
            print(f'обучение уже идёт, pid {old}. Смотрю лог, второй процесс не запускаю.',
                  flush=True)
            watched_pid = old
        else:
            watched_pid = None
    else:
        watched_pid = None

    resume = latest_ckpt(ckpt)
    fails_same = 0
    started_from = resume
    last_backup = time.monotonic()
    offset = 0
    interrupts = 0

    def launch(resume_path):
        nonlocal proc, watched_pid
        if proc is not None and getattr(proc, '_log', None) is not None:
            proc._log.close()
        cmd = cmd_for(resume_path)
        print('запуск:', ' '.join(cmd), flush=True)
        proc = start_process(cmd, log_path, child_env())
        watched_pid = proc.pid
        pid_path.write_text(str(proc.pid))
        print(f'pid {proc.pid}. Лог: {log_path}', flush=True)
        print('Один Interrupt обучение не останавливает. '
              'Два подряд — останавливают. Либо создайте файл '
              f'{stop}.', flush=True)

    if watched_pid is None:
        launch(resume)

    while True:
        try:
            if stop.exists():
                print('найден STOP, останавливаю обучение', flush=True)
                terminate(proc)
                if watched_pid and pid_alive(watched_pid):
                    os.kill(watched_pid, signal.SIGTERM)
                return 0
            offset = drain(log_path, offset)
            alive = proc.poll() is None if proc is not None else pid_alive(watched_pid or -1)
            if not alive:
                code = proc.returncode if proc is not None else None
                newest = latest_ckpt(ckpt)
                if code == 0:
                    print('обучение завершилось', flush=True)
                    backup_once(ckpt, backup_dir, run_name) if backup_dir else None
                    return 0
                print(f'процесс вышел с кодом {code}, поднимаю снова', flush=True)
                if backup_dir:
                    backup_once(ckpt, backup_dir, run_name)
                if newest is None or newest == started_from:
                    fails_same += 1
                else:
                    fails_same = 0
                    started_from = newest
                if fails_same >= max_same_failures:
                    print(f'{fails_same} падений без нового чекпоинта, останавливаюсь',
                          flush=True)
                    return 1
                time.sleep(min(poll_s, 5))
                launch(newest)
                interrupts = 0
                continue
            now = time.monotonic()
            if backup_dir and now - last_backup >= backup_every:
                backup_once(ckpt, backup_dir, run_name)
                last_backup = now
            time.sleep(poll_s)
            interrupts = 0
        except KeyboardInterrupt:
            interrupts += 1
            try:
                if interrupts >= 2:
                    print('остановка по двойному прерыванию', flush=True)
                    terminate(proc)
                    if watched_pid and pid_alive(watched_pid):
                        os.kill(watched_pid, signal.SIGTERM)
                    return 0
                print('прерывание проигнорировано, обучение продолжается. '
                      'Ещё раз подряд — остановить.', flush=True)
            except KeyboardInterrupt:
                print('остановка по двойному прерыванию', flush=True)
                terminate(proc)
                return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description='SSRL Colab supervisor')
    parser.add_argument('--run-name', default=RUN)
    parser.add_argument('--ckpt', type=Path, default=None)
    parser.add_argument('--backup-dir', type=Path,
                        default=Path('/content/drive/MyDrive/SSRL/backups'))
    parser.add_argument('--backup-every', type=float, default=900)
    parser.add_argument('--poll', type=float, default=20)
    parser.add_argument('--from-scratch', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('extra', nargs='*',
                        help='дополнительные аргументы Hydra для go1_train.py')
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    if args.self_test:
        return _self_test()

    run_name = args.run_name
    ckpt = (args.ckpt or (REPO / 'ckpt' / run_name)).resolve()
    log_path = ckpt.parent / f'{ckpt.name}_train.log'
    backup = args.backup_dir
    if not path_ok(Path('/content/drive/MyDrive')):
        backup = None
        print('Google Диск не подключён: чекпоинты остаются локально', flush=True)
    else:
        restore_from_drive(ckpt, backup, run_name)
    if args.from_scratch:
        for old in ckpt.glob('ms_epoch_*.pkl'):
            old.unlink()
    if not check_study_overrides(ckpt, args.extra, args.from_scratch):
        return 2

    def cmd_for(resume):
        return train_command(
            ckpt,
            None if args.from_scratch and resume is None else resume,
            args.extra,
            run_name)

    # from-scratch уже удалил pkl, resume будет None
    return supervise(cmd_for, ckpt, log_path, backup, args.backup_every, args.poll,
                     run_name=run_name)


def _self_test():
    root = Path(tempfile.mkdtemp(prefix='ssrl_sup_'))
    ckpt = root / 'ckpt'
    ckpt.mkdir()
    counter = root / 'n.txt'
    child = root / 'child.py'
    child.write_text(
        'import pathlib, sys\n'
        'p = pathlib.Path(sys.argv[1])\n'
        'n = int(p.read_text()) if p.exists() else 0\n'
        'p.write_text(str(n + 1))\n'
        'print("tick", n)\n'
        'raise SystemExit(0 if n else 1)\n',
        encoding='utf-8')
    log_path = root / 'train.log'

    def cmd_for(resume):
        return [sys.executable, '-u', str(child), str(counter)]

    code = supervise(cmd_for, ckpt, log_path, None, 3600, poll_s=0.05,
                     max_same_failures=3)
    got = counter.read_text()
    if code != 0 or got != '2':
        print(f'self-test failed code={code} counter={got}', flush=True)
        return 1
    print('self-test ok', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main() or 0)
