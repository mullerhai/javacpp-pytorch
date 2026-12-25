import os, sys, subprocess
# setsid: 完全脱离当前进程组 / 会话，
# 这样终端命令被中断、被杀都不会连带干掉 java
pid = os.fork()
if pid == 0:
    os.setsid()
    log = open(sys.argv[1], 'ab', buffering=0)
    os.dup2(log.fileno(), 1)
    os.dup2(log.fileno(), 2)
    os.execvp(sys.argv[2], sys.argv[2:])
    os._exit(1)
else:
    print("SPAWNED_PID=%d" % pid)
