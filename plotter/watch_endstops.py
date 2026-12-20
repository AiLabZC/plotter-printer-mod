#!/usr/bin/env python3
"""实时监测 Vyper 全部限位/光电头状态 (M119 over ESP3D WebSocket)，按 Ctrl+C 退出"""
import base64
import os
import re
import socket
import struct
import sys
import time
import urllib.request

HOST = sys.argv[1] if len(sys.argv) > 1 else "192.168.3.227"


def main():
    s = socket.create_connection((HOST, 81), timeout=5.0)
    key = base64.b64encode(os.urandom(16)).decode()
    s.sendall((
        f"GET / HTTP/1.1\r\nHost: {HOST}:81\r\nUpgrade: websocket\r\n"
        f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
    ).encode())
    s.settimeout(0.25)
    s.recv(4096)

    buf = b""
    last = None
    print(f"[实时监测光电头中 @ {HOST}] 用卡片/纸片挡住光电槽即可看到变化，按 Ctrl+C 退出...\n", flush=True)
    try:
        while True:
            urllib.request.urlopen(f"http://{HOST}/command?plain=M119", timeout=3.0).read()
            t_end = time.time() + 0.30
            out = []
            while time.time() < t_end:
                try:
                    chunk = s.recv(4096)
                    if not chunk:
                        break
                    buf += chunk
                    while len(buf) >= 2:
                        opcode = buf[0] & 0x0F
                        ln = buf[1] & 0x7F
                        off = 2
                        if ln == 126:
                            if len(buf) < 4: break
                            ln = struct.unpack("!H", buf[2:4])[0]; off = 4
                        elif ln == 127:
                            if len(buf) < 10: break
                            ln = struct.unpack("!Q", buf[2:10])[0]; off = 10
                        if len(buf) < off + ln: break
                        payload = buf[off:off + ln]
                        buf = buf[off + ln:]
                        if opcode in (1, 2):
                            out.append(payload.decode("utf-8", errors="replace"))
                except socket.timeout:
                    break
            pairs = re.findall(r"(x_min|y_min|z_min|z2_min|z_probe):\s*(open|TRIGGERED)", "".join(out))
            if pairs:
                st = dict(pairs)
                if st != last:
                    line = " | ".join(
                        f"{k}: {'🔴 TRIGGERED(亮)' if v == 'TRIGGERED' else '⚪ open'}"
                        for k, v in st.items()
                    )
                    print(f"[{time.strftime('%H:%M:%S')}] {line}", flush=True)
                    last = st
    except KeyboardInterrupt:
        print("\n[已停止监测]")
    finally:
        s.close()


if __name__ == "__main__":
    main()
