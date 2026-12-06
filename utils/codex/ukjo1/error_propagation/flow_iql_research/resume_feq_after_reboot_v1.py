"""One-shot, checkpoint-preserving restart for an explicitly prepared reboot.

The JSON plan and reports live in logs/. This helper never reboots the host,
changes experiment sources, or starts training during the original boot.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def read(path):
    return json.loads(Path(path).read_text())


def atomic(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def boot_id():
    return Path('/proc/sys/kernel/random/boot_id').read_text().strip()


def birth(pid):
    if not pid:
        return None
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return fields[19] if fields[0] != 'Z' else None
    except (OSError, IndexError):
        return None


def verify_files(plan):
    for filename, expected in plan['file_sha256'].items():
        digest = hashlib.sha256()
        with Path(filename).open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise RuntimeError(f'File changed after reboot preparation: {filename}')
    for filename in plan['must_remain_absent']:
        if Path(filename).exists():
            raise RuntimeError(f'Unexpected new checkpoint: {filename}')
    for study in plan['studies']:
        root = Path(study['root'])
        if (root / 'STOP').read_text() != plan['stop_text']:
            raise RuntimeError(f'STOP marker is no longer owned by this reboot plan: {root}')
        if read(root / 'controller_status.json').get('workers'):
            raise RuntimeError(f'Queue is not cleanly paused: {root}')


def runtime_env(plan):
    env = os.environ.copy()
    for key in ('CUDA_VISIBLE_DEVICES', 'JAX_PLATFORMS', 'JAX_PLATFORM_NAME', 'XLA_FLAGS', 'LD_PRELOAD'):
        env.pop(key, None)
    env.update(plan['environment'])
    return env


def wait_for_hardware(plan, seconds, status_path):
    deadline = time.monotonic() + seconds
    while True:
        try:
            if not os.path.ismount(plan['artifact_mount']):
                raise RuntimeError(f"Storage not mounted: {plan['artifact_mount']}")
            for study in plan['studies']:
                if not Path(study['artifact_root']).is_dir():
                    raise RuntimeError(f"Missing experiment storage: {study['artifact_root']}")
            result = subprocess.run(
                ['/usr/bin/nvidia-smi', '--query-gpu=index,uuid,driver_version', '--format=csv,noheader'],
                capture_output=True, text=True, timeout=20, check=True,
            )
            rows = [line for line in result.stdout.splitlines() if line.strip()]
            if len(rows) < 2:
                raise RuntimeError(f'Two GPUs required, found {len(rows)}')
            return rows
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            atomic(status_path, dict(phase='waiting_for_hardware', time=time.time(), error=str(exc)))
            print(f'Waiting for storage/GPUs: {exc}', flush=True)
            if time.monotonic() >= deadline:
                raise RuntimeError('Storage/GPU readiness timed out; queues remain paused') from exc
            time.sleep(min(20, max(0, deadline - time.monotonic())))


def check_jax(plan):
    code = '''import jax, jax.numpy as jnp
devices = jax.devices('gpu')
assert len(devices) >= 2, devices
for device in devices[:2]:
    with jax.default_device(device):
        a = jnp.ones((128, 128), dtype=jnp.float32)
        b = jax.jit(lambda x: x @ x)(a).block_until_ready()
        assert set(b.devices()) == {device}
        assert bool(jnp.all(jnp.isfinite(b)))
        print(device, 'GPU matmul OK', flush=True)
'''
    env = runtime_env(plan)
    env.update(XLA_PYTHON_CLIENT_PREALLOCATE='false', XLA_PYTHON_CLIENT_MEM_FRACTION='0.05')
    result = subprocess.run([plan['python'], '-c', code], cwd=plan['repo'], env=env,
                            text=True, capture_output=True, timeout=180)
    if result.returncode:
        raise RuntimeError(f'JAX GPU check failed: {result.stdout}\n{result.stderr}')
    print(result.stdout, flush=True)


def remove_cron(tag):
    current = subprocess.run(['/usr/bin/crontab', '-l'], capture_output=True, text=True)
    if current.returncode != 0:
        if 'no crontab' in current.stderr.lower():
            return
        raise RuntimeError(current.stderr)
    lines = current.stdout.splitlines(keepends=True)
    remaining = ''.join(line for line in lines if not line.rstrip().endswith(tag))
    if remaining != current.stdout:
        subprocess.run(['/usr/bin/crontab', '-'], input=remaining, text=True, check=True)


def resume(plan_path, wait_seconds):
    plan = read(plan_path)
    status_path = plan_path.parent / 'resume_status.json'
    if not plan['armed']:
        print('This one-shot restart is disarmed; no action.', flush=True)
        return
    if boot_id() == plan['paused_boot_id']:
        print('Still the original boot: queues stay paused; reboot is required.', flush=True)
        return
    with (plan_path.parent / 'resume.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = read(plan_path)
        if not plan['armed']:
            return
        started = []
        try:
            gpus = wait_for_hardware(plan, wait_seconds, status_path)
            verify_files(plan)
            check_jax(plan)
            # Old PIDs cannot be carried across boots. Preserve attempts/failures.
            for study in plan['studies']:
                root = Path(study['root'])
                status = read(root / 'controller_status.json')
                status.update(phase='resuming_after_reboot', pid=None, birth=None, workers={}, time=time.time())
                atomic(root / 'controller_status.json', status)
                atomic(root / 'supervisor_status.json', dict(phase='resuming_after_reboot', pid=None, time=time.time()))
            atomic(status_path, dict(phase='launching', boot_id=boot_id(), time=time.time(), gpus=gpus))
            for study in plan['studies']:
                root = Path(study['root'])
                (root / 'STOP').unlink()
                with (root / 'supervisor_stdout.log').open('a') as stream:
                    stream.write(f'\nREBOOT RESUME {time.time()} boot={boot_id()}\n')
                    stream.flush()
                    child = subprocess.Popen(
                        [plan['python'], '-u', '-m', study['module'], 'supervise', '--root', str(root)],
                        cwd=plan['repo'], env=runtime_env(plan), stdin=subprocess.DEVNULL,
                        stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
                    )
                started.append(dict(root=str(root), pid=child.pid, birth=birth(child.pid)))
            deadline = time.monotonic() + 120
            while True:
                ready = []
                for process in started:
                    status = read(Path(process['root']) / 'controller_status.json')
                    alive = process['birth'] is not None and birth(process['pid']) == process['birth']
                    controller_alive = status.get('birth') is not None and birth(status.get('pid')) == status['birth']
                    if not alive:
                        raise RuntimeError(f"Supervisor exited: {process['root']}")
                    ready.append(controller_alive and status['phase'] in ('running', 'waiting_for_predecessor'))
                if all(ready):
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError('Controllers did not start within 120 seconds')
                time.sleep(2)
            plan.update(armed=False, resumed_boot_id=boot_id(), resumed_at=time.time())
            atomic(plan_path, plan)
            atomic(status_path, dict(phase='resumed', time=time.time(), boot_id=boot_id(), supervisors=started, gpus=gpus))
        except BaseException as exc:
            for study in plan['studies']:
                stop = Path(study['root']) / 'STOP'
                if not stop.exists():
                    stop.write_text(plan['stop_text'])
            atomic(status_path, dict(phase='failed_paused', time=time.time(), error=repr(exc), supervisors=started))
            raise
        try:
            remove_cron(plan['cron_tag'])
        except Exception as exc:
            # Disarmed plan makes any remaining cron entry inert.
            print(f'Resumed successfully; could not remove inert cron entry: {exc}', flush=True)
        print('Both queues resumed; completed jobs are reused and saved RNG/optimizer states restored.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('check', 'resume', 'disarm'))
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--wait-seconds', type=int, default=1800)
    args = parser.parse_args()
    plan_path = args.plan.resolve()
    plan = read(plan_path)
    if args.action == 'check':
        verify_files(plan)
        print(json.dumps(dict(files_verified=len(plan['file_sha256']), armed=plan['armed'],
                              waiting_for_reboot=boot_id() == plan['paused_boot_id'],
                              studies=[s['root'] for s in plan['studies']]), indent=2))
    elif args.action == 'disarm':
        plan['armed'] = False
        atomic(plan_path, plan)
        remove_cron(plan['cron_tag'])
        print('Automatic restart disarmed; queues remain in their current state.')
    else:
        resume(plan_path, args.wait_seconds)


if __name__ == '__main__':
    main()
