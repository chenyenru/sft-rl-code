"""Run a command and record its wall time and memory (system python3, standard library only).

    python3 measure.py OUT.json -- COMMAND [ARG ...]

Writes OUT.json: rc, wall_s, rss_peak_gb (peak resident memory of the largest process the command started, from
getrusage), host_used_peak_gb (MemTotal - the lowest MemAvailable seen, sampled every 2 s: the whole host, page cache
excluded) and mem_total_gb. Exits with the command's exit code. The command's output goes where this script's goes.
"""
import json
import resource
import subprocess
import sys
import threading
import time


def meminfo():
  out = {}
  with open('/proc/meminfo') as f:
    for line in f:
      name, _, rest = line.partition(':')
      out[name] = int(rest.split()[0])   # kB
  return out


def main(argv):
  if len(argv) < 4 or argv[2] != '--':
    print(__doc__, file=sys.stderr)
    return 2
  out, cmd = argv[1], argv[3:]
  total = meminfo()['MemTotal']
  low = [meminfo()['MemAvailable']]
  stop = threading.Event()

  def sample():
    while not stop.wait(2):
      low[0] = min(low[0], meminfo()['MemAvailable'])

  threading.Thread(target=sample, daemon=True).start()
  t0 = time.time()
  rc = subprocess.call(cmd)
  wall = time.time() - t0
  stop.set()
  low[0] = min(low[0], meminfo()['MemAvailable'])
  peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss   # kB on Linux
  gb = 1024 ** 2
  with open(out, 'w') as f:
    json.dump(dict(rc=rc, wall_s=round(wall), rss_peak_gb=round(peak / gb, 1),
                   host_used_peak_gb=round((total - low[0]) / gb, 1), mem_total_gb=round(total / gb, 1)), f)
  return rc


if __name__ == '__main__':
  sys.exit(main(sys.argv))
