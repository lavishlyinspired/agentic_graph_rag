import os, threading
from dataclasses import dataclass

@dataclass
class Budget:
    max_input: int = int(os.getenv("MAX_INPUT_TOKENS", "600000"))
    max_output: int = int(os.getenv("MAX_OUTPUT_TOKENS", "120000"))
    max_total: int = int(os.getenv("MAX_TOTAL_TOKENS", "700000"))
    _in: int = 0
    _out: int = 0
    _lock: threading.Lock = threading.Lock()

    def account(self, input_tokens: int, output_tokens: int):
        with self._lock:
            self._in += input_tokens
            self._out += output_tokens
            if self._in > self.max_input or self._out > self.max_output or (self._in + self._out) > self.max_total:
                raise RuntimeError("LLM token budget exceeded")

    @property
    def usage(self):
        return {"input": self._in, "output": self._out, "total": self._in + self._out}
