# SPDX-License-Identifier: MIT
"""One host buffer (pinned on CUDA) that a packed forward's inputs are written into, uploaded with ONE copy.

``begin(nbytes)`` starts a new batch, ``put(nbytes)`` hands out the next 16-byte-aligned section (write it through
``np_view``), ``upload()`` copies everything to a persistent device buffer (asynchronously from pinned memory), and
``dev_view`` reads a section back as a typed device tensor. The next ``begin`` moves on to another
host buffer, waiting if that one's last upload is still pending, so several batches can be in flight.
On CPU the "device" buffer is the host buffer itself.
"""
import numpy as np
import torch


def _ceil(n, m=16):
    return -(-n // m) * m


# (name, dtype, per-token tail shape) of the sections of ``LiveTokenizer.export_packed``, in layout order
TOKEN_SECTIONS = (("kind", np.uint8, ()), ("actor", np.uint8, ()), ("target", np.uint8, ()), ("tile", np.uint8, ()),
                  ("tile2", np.uint8, ()), ("sub", np.uint8, ()), ("round_idx", np.uint8, ()), ("turn", np.uint8, ()),
                  ("flags", np.uint16, ()), ("meld", np.uint8, (4,)), ("numeric", np.float16, (28,)),
                  ("hand", np.uint8, (37,)), ("reveal", np.uint8, (37,)), ("cat", np.uint8, (10,)))


class HostStage:
    def __init__(self, device, capacity=1 << 20):
        self.device = torch.device(device)
        self.pin = self.device.type == "cuda"
        self.used = self.cap = 0
        self.generation = -1  # bumped when the buffers are reallocated (device addresses change)
        self._grow(capacity)

    @torch.inference_mode(False)    # ordinary tensors, whoever asks: torch.compile takes views of them
    def _grow(self, cap):
        self.cap = cap
        self.generation += 1
        if self.pin and self.generation:
            torch.cuda.synchronize()    # work in flight may still read the old device buffer
        # host buffers take turns, so a batch can be written while earlier uploads are still pending: [buffer, last upload]
        self.hosts = [[torch.empty(cap, dtype=torch.uint8, pin_memory=self.pin), None] for _ in range(4 if self.pin else 1)]
        self._use(0)
        self.dev = torch.empty(cap, dtype=torch.uint8, device=self.device) if self.pin else self.host

    def _use(self, i):
        self.turn = i
        self.host, done = self.hosts[i]
        if done is not None:
            done.synchronize()
        self.np = self.host.numpy()

    def begin(self, nbytes):
        """New batch of at most `nbytes` (sections' alignment padding excluded: add 16 per section)."""
        if nbytes > self.cap:
            self._grow(max(nbytes, 2 * self.cap))
        else:
            self._use((self.turn + 1) % len(self.hosts))
        self.used = 0

    def put(self, nbytes):
        off = _ceil(self.used)
        self.used = off + nbytes
        if self.used > self.cap:
            raise RuntimeError(f"stage overflow: {self.used} > {self.cap} bytes (begin() was given too little)")
        return off

    def np_view(self, off, dtype, shape):
        n = int(np.prod(shape))
        return self.np[off:off + n * np.dtype(dtype).itemsize].view(dtype).reshape(shape)

    def upload(self):
        n = _ceil(self.used)
        if self.pin:
            self.dev[:n].copy_(self.host[:n], non_blocking=True)
            done = self.hosts[self.turn][1] = torch.cuda.Event()
            done.record()
        return self.dev

    def dev_view(self, off, dtype, shape):
        n = int(np.prod(shape))
        size = torch.empty(0, dtype=dtype).element_size()
        return self.dev[off:off + n * size].view(dtype).view(*shape)
