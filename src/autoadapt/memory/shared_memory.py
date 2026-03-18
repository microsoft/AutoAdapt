# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


import threading

class SharedMemory:
    def __init__(self, initial_data=None):
        """
        Initializes the shared memory with an optional dictionary.

        :param initial_data: A dictionary to initialize shared memory (default is empty).
        """
        self._data = initial_data.copy() if initial_data else {}  # Initialize with a copy to avoid mutation
        self._lock = threading.Lock()  # Lock for thread-safe operations

    def set(self, key, value):
        """Thread-safe method to set a value in shared memory."""
        with self._lock:
            self._data[key] = value

    def get(self, key, default=None):
        """Thread-safe method to get a value from shared memory."""
        with self._lock:
            return self._data.get(key, default)