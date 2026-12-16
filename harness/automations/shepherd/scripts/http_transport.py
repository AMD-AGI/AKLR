import json
import urllib.error
import urllib.parse
import urllib.request

RESPONSE_MAX_BYTES = 16 << 20
ERROR_PREVIEW_CHARS = 300
USER_AGENT = "aklr-shepherd"


class MalformedJsonError(ValueError):
    pass


class NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


OPENER = urllib.request.build_opener(NoRedirectHandler)


def build_opener(*handlers):
    return urllib.request.build_opener(NoRedirectHandler, *handlers)


def describe(method, url):
    return f"{method} {urllib.parse.urlsplit(url).path}"


def send_http_request(method, url, headers, body, opener=OPENER):
    request = urllib.request.Request(url, data=body, method=method, headers=headers)
    try:
        with opener.open(request, timeout=60) as response:
            return response.status, response.read(RESPONSE_MAX_BYTES)
    except urllib.error.HTTPError as error:
        return error.code, error.read(RESPONSE_MAX_BYTES)


def send_json(method, url, token, body=None, accept="application/json", opener=OPENER):
    headers = {"Authorization": f"Bearer {token}", "Accept": accept, "User-Agent": USER_AGENT}
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    return send_http_request(method, url, headers, data, opener=opener)


def error_preview(text, redact):
    return redact(text.decode(errors="replace"))[:ERROR_PREVIEW_CHARS]


def decode_json(where, status, text):
    if not text.strip():
        return None
    try:
        return json.loads(text)
    except ValueError:
        if 200 <= status < 300:
            raise MalformedJsonError(f"{where}: {status}, and the answer is not JSON") from None
        return None
