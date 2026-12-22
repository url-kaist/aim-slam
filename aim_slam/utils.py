import torch
import time
import os 
import pynvml as nvml


class TicToc:
    def __init__(self):
        self.start_time = time.time()

    def toc(self, subject=''):
        dt = time.time() - self.start_time
        fps = 1 / dt if dt > 0 else float('inf')
        self.start_time = time.time()
        return fps
        
def printc(string, color = 'green'):
    
    colors = {
        'red': '\033[91m',
        'green': '\033[92m',
        'yellow': '\033[93m',
        'blue': '\033[94m',
        'magenta': '\033[95m',
        'cyan': '\033[96m',
        'white': '\033[97m',
        'reset': '\033[0m',
        'pink': '\033[38;5;205m',
    }
    
    print(f"{colors[color]}{string}{colors['reset']}")


def gather0(M, idx):
    return torch.index_select(M, 0, idx)


def get_gpu_usage(gpu_stats):
    
    try:
        dev = torch.cuda.current_device()
        pid = os.getpid()
        ts  = time.time()
        # PyTorch memory (bytes)
        alloc_b        = torch.cuda.memory_allocated(dev)
        reserved_b     = torch.cuda.memory_reserved(dev)
        max_alloc_b    = torch.cuda.max_memory_allocated(dev)
        max_reserved_b = torch.cuda.max_memory_reserved(dev)

        # optional: utilization / per-process memory via NVML
        util_gpu = ""
        mem_proc_mb = ""
        try:
            nvml.nvmlInit()
            handle = nvml.nvmlDeviceGetHandleByIndex(dev)
            util = nvml.nvmlDeviceGetUtilizationRates(handle)
            util_gpu = getattr(util, "gpu", "")
            # memory used by the current process
            procs = nvml.nvmlDeviceGetComputeRunningProcesses_v2(handle)
            for p in procs:
                if int(getattr(p, "pid", -1)) == pid:
                    # bytes -> MB
                    mem_proc_mb = round(getattr(p, "usedGpuMemory", 0) / (1024**2), 3)
                    break
        except Exception:
            pass

        gpu_stats.append({
            "alloc_MB": round(alloc_b / (1024**2), 3),
            "reserved_MB": round(reserved_b / (1024**2), 3),
            "max_alloc_MB": round(max_alloc_b / (1024**2), 3),
            "max_reserved_MB": round(max_reserved_b / (1024**2), 3),
            "util_gpu(%)": util_gpu,
            "proc_mem_MB": mem_proc_mb,
        })
    except Exception:
        pass