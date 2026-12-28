"""GitHub: the API of one repository, Markdown for its comments and the outputs of a step."""

import json
import os
import re
import subprocess
import tempfile
import time
import zipfile

# The account of a workflow's own token.
BOT = "github-actions[bot]"
# How long to wait before each further attempt to read. An outage of GitHub often lasts a minute.
RETRY_SECONDS = (5, 15, 45)
MAX_CODE_LENGTH = 300
MAX_TEXT_LENGTH = 150


class GitHubError(Exception):
    """A failed call, with GitHub's reason."""


class Repository:
    """Calls the API through `gh`. Paths are relative to the repository, like `commits/main`."""

    def __init__(self, name):
        self.name = name
        # All workflows of a repository share the 1,000 calls per hour of their own token. A job that reads much sets
        # this to a token of the shepherd App, which has a limit of its own.
        read_token = os.environ.get("GH_READ_TOKEN")
        self.read_environment = {**os.environ, **({"GH_TOKEN": read_token} if read_token else {})}

    def get(self, path):
        return json.loads(self._read(path))

    def list(self, path, key=None):
        """Every item of a paginated list. `key` names the list in an object page, like `workflow_runs`."""
        pages = json.loads(self._read("--paginate", "--slurp", path))
        return [item for page in pages for item in (page[key] if key else page)]

    def send(self, method, path, body):
        """Change something, in one attempt: a failed call may have taken effect."""
        return json.loads(self._run_gh("--method", method, "--input", "-", path, body=body) or "null")

    def list_artifacts(self, run_id):
        """The artifacts of every attempt of the run."""
        return self.list(f"actions/runs/{run_id}/artifacts?per_page=100", "artifacts")

    def download_artifact(self, artifact, directory):
        """Extract an artifact that `list_artifacts` returned into the directory."""
        path = f"actions/artifacts/{artifact['id']}/zip"
        try:
            # On the disk, because traces have some GB.
            with tempfile.TemporaryFile() as downloaded:
                self._read(path, output=downloaded)
                with zipfile.ZipFile(downloaded) as archive:
                    archive.extractall(directory)
        except (GitHubError, zipfile.BadZipFile) as error:
            raise GitHubError(f"{artifact['name']}: {error}") from error

    def _read(self, *arguments, output=None):
        for seconds in RETRY_SECONDS:
            try:
                return self._run_gh(*arguments, output=output)
            except GitHubError as error:
                if "HTTP 4" in str(error):
                    raise
            time.sleep(seconds)
        return self._run_gh(*arguments, output=output)

    def _run_gh(self, *arguments, body=None, output=None):
        """What the call answers, or None when it goes to the file `output`."""
        *options, path = arguments
        command = ["gh", "api", *options, f"repos/{self.name}/{path}"]
        environment = self.read_environment if body is None else os.environ
        if output:
            # A failed attempt may have written a part.
            output.seek(0)
            output.truncate()
        done = subprocess.run(
            command,
            input=json.dumps(body).encode(),
            stdout=output or subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=environment,
        )
        if done.returncode != 0:
            raise GitHubError(done.stderr.decode().strip())
        return done.stdout


def as_code(text):
    """Text of an agent or a script as one line of code, in which no mention, link or markup takes effect."""
    if not text:
        return "-"
    line = " ".join(str(text).split()).replace("`", "'").replace("|", "/")
    return f"`{line[:MAX_CODE_LENGTH]}`"


def as_text(text):
    """Text of an agent or a script as one short line of prose, which cannot mention, link or break a table either."""
    if not text:
        return "-"
    line = " ".join(str(text).split())
    line = line if len(line) <= MAX_TEXT_LENGTH else f"{line[:MAX_TEXT_LENGTH]}…"
    escaped = re.sub(r"([!-/:-@\[-`{-~])", r"\\\1", line)
    # GitHub looks for mentions and issue numbers after it resolved the escapes. A space without width hides them.
    return re.sub(r"([@#])", "\\1\u200b", escaped)


def table_lines(rows):
    """A table. A row without a cell for one of the headings gets a dash there."""
    headings = list(dict.fromkeys(heading for row in rows for heading in row))
    lines = [
        headings,
        ["---"] * len(headings),
        *([row.get(heading, "-") for heading in headings] for row in rows),
    ]
    return [f"| {' | '.join(map(str, cells))} |" for cells in lines]


def set_output(name, value):
    """Set an output of the current step, as JSON."""
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        output.write(f"{name}={json.dumps(value)}\n")
