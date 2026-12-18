# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import logging
import os
import sys

import torch.distributed as dist


class Logger:
    """AKLR's log: the "aklr" logger, at the level AKLR_LOG_LEVEL names (WARNING by default), written to
    stderr whatever logging the engine sets up. Every call can ask for once (at most once a process)
    and rank (only on that distributed rank).
    """

    def __init__(self) -> None:
        level = os.environ.get("AKLR_LOG_LEVEL", "WARNING").upper()
        if not isinstance(logging.getLevelName(level), int):
            raise ValueError(f"AKLR_LOG_LEVEL={level!r} is not a logging level")
        self._logger = logging.getLogger("aklr")
        self._logger.setLevel(level)
        self._logger.propagate = False
        if not self._logger.handlers:
            handler = logging.StreamHandler(sys.stderr)
            handler.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] [aklr] %(message)s"))
            self._logger.addHandler(handler)
        self._logged: set[tuple[int, str]] = set()

    def log(self, level: int, msg: str, *args: object, once: bool = False, rank: int | None = None) -> None:
        if not self._logger.isEnabledFor(level):
            return
        if rank is not None and (dist.get_rank() if dist.is_initialized() else 0) != rank:
            return
        if once:
            text = msg % args if args else msg
            if (level, text) in self._logged:
                return
            self._logged.add((level, text))
        self._logger.log(level, msg, *args)

    def debug(self, msg: str, *args: object, once: bool = False, rank: int | None = None) -> None:
        self.log(logging.DEBUG, msg, *args, once=once, rank=rank)

    def info(self, msg: str, *args: object, once: bool = False, rank: int | None = None) -> None:
        self.log(logging.INFO, msg, *args, once=once, rank=rank)

    def warning(self, msg: str, *args: object, once: bool = False, rank: int | None = None) -> None:
        self.log(logging.WARNING, msg, *args, once=once, rank=rank)

    def error(self, msg: str, *args: object, once: bool = False, rank: int | None = None) -> None:
        self.log(logging.ERROR, msg, *args, once=once, rank=rank)


logger = Logger()
