"""Tiny SSH/SFTP helper for the A800 host (paramiko). Password from SSH_PW env only.

Usage:
  _remote.py run  <host> < command_file        (exec remote bash, print stdout/stderr/rc)
  _remote.py put  <host> <local> <remote>      (upload)
  _remote.py get  <host> <remote> <local>      (download)
"""
import os, sys, io, base64, hashlib, time, paramiko

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
mode, host = sys.argv[1], sys.argv[2]
pw = os.environ["SSH_PW"]


def connect():
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(host, username=os.environ.get("SSH_USER", "q4user"), password=pw, timeout=15, allow_agent=False, look_for_keys=False)
    return c


if mode == "run":
    cmd = sys.stdin.read()
    c = connect()
    chan = c.get_transport().open_session()
    chan.set_combine_stderr(True)
    chan.exec_command(cmd)
    out = []
    while True:
        data = chan.recv(65536)
        if not data:
            break
        sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()
    rc = chan.recv_exit_status()
    sys.stdout.write("\n[EXIT %d]\n" % rc)
    c.close()
elif mode == "put":
    local, remote = sys.argv[3], sys.argv[4]
    c = connect()
    sftp = c.open_sftp()
    sftp.put(local, remote)
    sftp.close()
    c.close()
    h = hashlib.md5(open(local, "rb").read()).hexdigest()
    print("uploaded %s -> %s size=%d md5=%s" % (local, remote, os.path.getsize(local), h))
elif mode == "get":
    remote, local = sys.argv[3], sys.argv[4]
    c = connect()
    sftp = c.open_sftp()
    sftp.get(remote, local)
    sftp.close()
    c.close()
    print("downloaded %s -> %s size=%d" % (remote, local, os.path.getsize(local)))
