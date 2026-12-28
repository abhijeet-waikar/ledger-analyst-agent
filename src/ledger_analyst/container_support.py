"""Make Testcontainers work against Docker Desktop on macOS.

Docker Desktop talks to the daemon over a per-user socket (~/.docker/run/docker.sock).
Testcontainers detects that path and bind-mounts it into its Ryuk reaper container -- but
inside the VM that path does not exist, so Ryuk cannot reach the daemon, exits
immediately, and auto_remove deletes it before anything can inspect it. Every container
start then fails with "container did not become running" or "port mapping ... is not
available", neither of which points at the socket.

Ryuk only needs a path that resolves to the daemon inside the VM, and Docker Desktop
always provides /var/run/docker.sock there.

This lives in the package rather than in a pytest conftest because it is needed by two
callers that share no test infrastructure: the integration tests, and the eval harness,
which spins up its own throwaway database outside pytest entirely. The first version of
this fix was in a conftest, which meant `make eval` hit the original failure.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

SOCKET_INSIDE_THE_VM = "/var/run/docker.sock"
OVERRIDE_ENV = "TESTCONTAINERS_DOCKER_SOCKET_OVERRIDE"


def prepare_testcontainers() -> None:
    """Point Ryuk at a socket it can actually reach. Safe to call repeatedly.

    Respects an explicit override from a developer or from CI, and leaves a
    rootless-Docker socket under /run/user/... alone -- the rewrite only applies when the
    detected socket is a user-scoped Docker Desktop one.
    """
    if os.environ.get(OVERRIDE_ENV):
        return  # already decided

    try:
        from testcontainers.core.config import testcontainers_config
    except ImportError:
        # testcontainers is a dev extra; nothing to prepare without it.
        return

    detected = testcontainers_config.ryuk_docker_socket
    if detected == SOCKET_INSIDE_THE_VM or not detected.startswith(str(Path.home())):
        return

    os.environ[OVERRIDE_ENV] = SOCKET_INSIDE_THE_VM
    # Set the live config object too: its value is cached after the first read.
    testcontainers_config.ryuk_docker_socket = SOCKET_INSIDE_THE_VM
    logger.debug("pointed the testcontainers reaper at %s", SOCKET_INSIDE_THE_VM)


def docker_available() -> bool:
    try:
        import docker

        docker.from_env().ping()
    except Exception:
        return False
    return True
