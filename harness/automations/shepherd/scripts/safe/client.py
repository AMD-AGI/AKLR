import ssl
import urllib.request

import http_transport

SAFE_KEY_VARIABLES = ("USER_APIKEY", "SAFE_API_KEY")
REDACTED_VALUES = set()


class SafeRequestError(Exception):
    pass


class SafeTransientError(SafeRequestError):
    pass


def build_https_opener(environ, ca_variable):
    extra = environ.get(ca_variable, "").strip()
    if not extra:
        return http_transport.OPENER
    context = ssl.create_default_context()
    try:
        context.load_verify_locations(cadata=extra)
    except ssl.SSLError as error:
        raise ValueError(f"{ca_variable} is not a PEM certificate: {error}") from None
    return http_transport.build_opener(urllib.request.HTTPSHandler(context=context))


def register_sensitive_values(*values):
    REDACTED_VALUES.update(value for value in values if isinstance(value, str) and value)


def redact(text):
    for value in sorted(REDACTED_VALUES, key=len, reverse=True):
        text = text.replace(value, "***")
    return text


class SafeClient:
    def __init__(self, config, environ):
        keys = [environ.get(name) for name in SAFE_KEY_VARIABLES]
        register_sensitive_values(*keys, environ.get("ANTHROPIC_API_KEY"))
        self.api_key = next((key for key in keys if key), None)
        if not self.api_key:
            raise ValueError(f"needs {' or '.join(SAFE_KEY_VARIABLES)}")
        self.url = config["url"].rstrip("/") + "/api/v1"
        self.opener = build_https_opener(environ, "SHEPHERD_SAFE_CA")

    def request(self, method, path, body=None, tolerated=()):
        url = self.url + path
        where = http_transport.describe(method, url)
        try:
            status, text = http_transport.send_json(method, url, self.api_key, body, opener=self.opener)
        except OSError as error:
            raise SafeTransientError(redact(f"{where}: {error}")) from None
        if not 200 <= status < 300 and status not in tolerated:
            failure = SafeTransientError if status == 429 or status >= 500 else SafeRequestError
            preview = http_transport.error_preview(text, redact)
            raise failure(redact(f"{where}: {status} {preview}"))
        try:
            answer = http_transport.decode_json(where, status, text)
        except http_transport.MalformedJsonError as error:
            raise SafeRequestError(str(error)) from None
        if status == 404 and not (isinstance(answer, dict) and isinstance(answer.get("errorCode"), str)):
            raise SafeRequestError(f"{where}: 404, and the answer is not SaFE's own")
        return status, answer
