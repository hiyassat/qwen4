import logging
import threading
from typing import TYPE_CHECKING

from app.config import settings

if TYPE_CHECKING:
    from pyftpdlib.servers import FTPServer

logger = logging.getLogger(__name__)


class FTPServerManager:
    """Background FTP server confined to the sandbox workspace."""

    def __init__(self) -> None:
        self._thread: threading.Thread | None = None
        self._server: FTPServer | None = None
        self._running = False

    @property
    def running(self) -> bool:
        return self._running

    def start(self) -> None:
        if not settings.ftp_enabled or self._running:
            return
        self._thread = threading.Thread(target=self._run, name="sandbox-ftp", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._server:
            try:
                self._server.close_all()
            except Exception:
                logger.exception("Error closing FTP server")
        self._running = False

    def _run(self) -> None:
        try:
            from pyftpdlib.authorizers import DummyAuthorizer
            from pyftpdlib.handlers import FTPHandler
            from pyftpdlib.servers import ThreadedFTPServer
        except ImportError:
            logger.warning("pyftpdlib not installed; FTP server disabled")
            return

        settings.ensure_dirs()
        authorizer = DummyAuthorizer()
        authorizer.add_user(
            settings.ftp_user,
            settings.ftp_password,
            str(settings.sandbox_root),
            perm="elradfmw",
        )

        handler = FTPHandler
        handler.authorizer = authorizer
        handler.banner = "Agentic Sandbox FTP"
        handler.passive_ports = range(settings.ftp_passive_port_min, settings.ftp_passive_port_max + 1)
        masq = (settings.ftp_masquerade_address or "").strip()
        if masq:
            handler.masquerade_address = masq

        address = (settings.ftp_host, settings.ftp_port)
        self._server = ThreadedFTPServer(address, handler)
        self._running = True
        logger.info("FTP server started on %s:%s (root=%s)", settings.ftp_host, settings.ftp_port, settings.sandbox_root)
        try:
            self._server.serve_forever()
        except Exception:
            logger.exception("FTP server crashed")
        finally:
            self._running = False

    def status(self) -> dict:
        connect_host = (settings.ftp_masquerade_address or "127.0.0.1").strip()
        return {
            "enabled": settings.ftp_enabled,
            "running": self._running,
            "bind_host": settings.ftp_host,
            "connect_host": connect_host,
            "port": settings.ftp_port,
            "user": settings.ftp_user,
            "url": f"ftp://{settings.ftp_user}:***@{connect_host}:{settings.ftp_port}",
            "root": str(settings.sandbox_root),
            "passive_ports": f"{settings.ftp_passive_port_min}-{settings.ftp_passive_port_max}",
            "masquerade_address": settings.ftp_masquerade_address or None,
        }


ftp_server_manager = FTPServerManager()
