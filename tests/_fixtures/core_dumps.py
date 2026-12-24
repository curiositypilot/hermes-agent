"""Keep processes that tests crash on purpose away from the host's crash collector."""


def keep_crashes_from_host_collector() -> None:
    """Set the soft ``RLIMIT_CORE`` of this process, and so of every child, to 1 byte.

    Some tests kill a child with SIGTRAP or SIGXFSZ. On hosts where ``kernel.core_pattern`` pipes to
    a collector (apport, systemd-coredump) each one files a host crash report, and a few in one
    second push Ubuntu's whoopsie units over their start limit, leaving them failed.

    The value is 1, not 0: for a piped ``core_pattern`` Linux ignores the limit, 0 included
    (core(5)), except for the special value 1, which skips the collector (``do_coredump`` in the
    kernel's ``fs/coredump.c``). Exit codes do not change. The hard limit stays as it is, so a test
    that wants a core can raise the soft limit again.
    """
    try:
        import resource
    except ImportError:  # Windows
        return
    _, hard = resource.getrlimit(resource.RLIMIT_CORE)
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (1, hard))
    except (ValueError, OSError):  # hard limit 0: the soft limit cannot go above it
        pass
