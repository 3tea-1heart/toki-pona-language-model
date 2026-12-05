"""Sample Windows WDDM dedicated bytes for this PID via English PDH counter names."""
import ctypes as C
import os
import threading


class CounterItem(C.Structure):
    class Value(C.Structure):
        _fields_ = [("status", C.c_uint32), ("value", C.c_int64)]
    _fields_ = [("name", C.c_wchar_p), ("sample", Value)]


class GPUMeter:
    def __init__(self):
        self.peak = None
        self.samples = 0
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        if os.name == "nt":
            self.thread.start()

    def stop(self):
        self.done.set()
        if self.thread.is_alive():
            self.thread.join(timeout=3)
        return {"wddm_dedicated_sample_peak_MiB": self.peak, "wddm_samples": self.samples}

    def _run(self):
        pdh = C.windll.pdh
        query, counter = C.c_void_p(), C.c_void_p()
        if pdh.PdhOpenQueryW(None, 0, C.byref(query)):
            return
        try:
            path = r"\GPU Process Memory(*)\Dedicated Usage"
            if pdh.PdhAddEnglishCounterW(query, path, 0, C.byref(counter)):
                return
            prefix = f"pid_{os.getpid()}_"
            while not self.done.is_set():
                pdh.PdhCollectQueryData(query)
                length, count = C.c_uint32(), C.c_uint32()
                fmt = 0x400  # PDH_FMT_LARGE
                pdh.PdhGetFormattedCounterArrayW(counter, fmt, C.byref(length), C.byref(count), None)
                if length.value:
                    buf = C.create_string_buffer(length.value)
                    status = pdh.PdhGetFormattedCounterArrayW(counter, fmt, C.byref(length), C.byref(count), buf)
                    if status == 0:
                        rows = C.cast(buf, C.POINTER(CounterItem))
                        used = [rows[i].sample.value for i in range(count.value)
                                if rows[i].name.startswith(prefix) and rows[i].sample.status in (0, 1)]
                        if used:
                            self.samples += 1
                            self.peak = max(self.peak or 0, sum(used)/2**20)
                self.done.wait(0.25)
        finally:
            pdh.PdhCloseQuery(query)
