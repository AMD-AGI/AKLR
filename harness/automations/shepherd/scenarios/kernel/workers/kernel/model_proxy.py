"""A local endpoint for the model that adds the API key, so that the agent and the code it writes never hold it:

python model_proxy.py UPSTREAM_URL MODEL PORT < KEY
"""

import http.client
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

# Headers of one connection, and those that carry a credential.
NOT_FORWARDED = {
    "host",
    "connection",
    "transfer-encoding",
    "accept-encoding",
    "content-length",
    "authorization",
    "x-api-key",
    "ocp-apim-subscription-key",
}
TIMEOUT_SECONDS = 1800
SERVED_PATHS = ("/v1/messages", "/v1/messages/count_tokens")


def create_model_proxy(upstream_url, api_key, model, port=0):
    """The server of the one model on a local port, by default a free one."""
    if not api_key:
        raise ValueError("the API key is empty")
    upstream = urlsplit(upstream_url)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if urlsplit(self.path).path not in SERVED_PATHS or requested_model(body) != model:
                self.send_error(403, f"only messages to {model} are served")
                return
            headers = {
                name: value for name, value in self.headers.items() if name.lower() not in NOT_FORWARDED
            }
            headers |= {"x-api-key": api_key, "Ocp-Apim-Subscription-Key": api_key}
            connect = (
                http.client.HTTPSConnection if upstream.scheme == "https" else http.client.HTTPConnection
            )
            connection = connect(upstream.netloc, timeout=TIMEOUT_SECONDS)
            try:
                connection.request("POST", upstream.path.rstrip("/") + self.path, body, headers)
                self.send_upstream_response(connection.getresponse())
            finally:
                connection.close()

        def send_upstream_response(self, response):
            self.send_response(response.status)
            for name, value in response.getheaders():
                if name.lower() not in NOT_FORWARDED:
                    self.send_header(name, value)
            # HTTP/1.0: the end of the connection ends the body, so a stream passes through as it arrives.
            self.end_headers()
            while chunk := response.read1(65536):
                self.wfile.write(chunk)
                self.wfile.flush()

        def log_message(self, *arguments):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def requested_model(body):
    try:
        return json.loads(body)["model"]
    except (ValueError, KeyError, TypeError):
        return None


if __name__ == "__main__":
    url, served_model, port = sys.argv[1:]
    create_model_proxy(url, sys.stdin.read().strip(), served_model, int(port)).serve_forever()
