"""Progress counted as work completes, independent of the order results are used in.

Workers put one item on ``queue`` per unit they finish; a thread in the
orchestrating process counts them and logs one line each, so the count follows
completion order while the orchestrator still consumes results in submission
order (onboard's deterministic daily writes, reduce's month-by-month spectra).
"""
import logging
import queue
import threading


class ReadProgress:
    def __init__(self, total, parallel=False, *,
                 message="Progress: read %d / %d raw files",
                 logger_name="fluxit.onboard"):
        self.manager = None
        if parallel:
            from multiprocessing import Manager
            self.manager = Manager()
            self.queue = self.manager.Queue()
        else:
            self.queue = queue.Queue()
        self.total = total
        self.done = 0
        self.message = message
        self.logger = logging.getLogger(logger_name)
        self.thread = threading.Thread(target=self._consume, daemon=True)
        self.thread.start()

    def _consume(self):
        while True:
            item = self.queue.get()
            if item is None:
                return
            self.done += 1
            self.logger.info(self.message, self.done, self.total)

    def close(self):
        """Stop counting once every item already put has been logged."""
        self.queue.put(None)
        self.thread.join()
        if self.manager is not None:
            self.manager.shutdown()
