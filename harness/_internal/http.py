"""HTTP handlers for authenticated service clients."""

from urllib.request import HTTPRedirectHandler


class NoRedirects(HTTPRedirectHandler):
    """Keep credentials on the configured endpoint."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None
