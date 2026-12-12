"""Runs a command and reports its wall time, peak host RSS and the peak GPU
VRAM / GTT usage above the level before the start (sampled every 5 ms)."""
import subprocess, sys, time, resource
import glob
dev = glob.glob("/sys/class/drm/card*/device/mem_info_vram_used")[0].rsplit("/", 1)[0] + "/"
rd = lambda f: int(open(dev + f).read())
base_v, base_g = rd("mem_info_vram_used"), rd("mem_info_gtt_used")
peak_v, peak_g = base_v, base_g
t0 = time.time()
p = subprocess.Popen(sys.argv[1:], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
out = []
import threading
threading.Thread(target=lambda: out.extend(p.stdout), daemon=True).start()
while p.poll() is None:
    peak_v, peak_g = max(peak_v, rd("mem_info_vram_used")), max(peak_g, rd("mem_info_gtt_used"))
    time.sleep(0.005)
time.sleep(0.1)
rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
for l in out:
    if "INFO" not in l and "WARNING" not in l: print("   " + l.rstrip())
print(f"   exit {p.returncode}, wall {time.time()-t0:.1f} s, peak host RSS {rss:.0f} MB, "
      f"peak VRAM +{(peak_v-base_v)/2**20:.0f} MB, peak GTT +{(peak_g-base_g)/2**20:.0f} MB")
