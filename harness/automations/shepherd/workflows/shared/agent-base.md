---
engine:
  id: claude
  env:
    ANTHROPIC_API_KEY: ${{ secrets.SHEPHERD_LLM_API_KEY }}
    ANTHROPIC_BASE_URL: https://llm-api.amd.com/Anthropic
    GIT_AUTHOR_NAME: aklr-shepherd[bot]
    GIT_AUTHOR_EMAIL: 360608838+aklr-shepherd[bot]@users.noreply.github.com
    GIT_COMMITTER_NAME: aklr-shepherd[bot]
    GIT_COMMITTER_EMAIL: 360608838+aklr-shepherd[bot]@users.noreply.github.com

max-daily-ai-credits: -1

pre-steps:
  # ci's jobs run in containers as root on the same machines, and only root can delete what they leave. A gh-aw job leaves
  # its folders too, and where aw-prompts is left, gh-aw copies the next prompt into it, not over it. The image is one
  # gh-aw pulls anyway
  - name: Start without what earlier jobs left
    run: |
      [[ "$GITHUB_WORKSPACE" == "$RUNNER_WORKSPACE"/* ]] || { echo "::error::unexpected workspace $GITHUB_WORKSPACE"; exit 1; }
      docker run --rm --network none --user 0 --entrypoint sh \
        -v "$GITHUB_WORKSPACE:/workspace" -v "$RUNNER_TEMP/gh-aw:/gh-aw" \
        ghcr.io/github/gh-aw-firewall/squid:0.30.2@sha256:2a78e543c1cdce11e7970d87aab8c2c9320991308d22ff222f2c23cefdd0de1f \
        -c 'find /workspace -mindepth 1 -delete && cd /gh-aw && rm -rf agent aw-prompts home sandbox'
  # aklr-cpu has none, and gh-aw installs its sandbox with it
  - name: Install gh
    env:
      SHA256: ca6e7641214fbd0e21429cec4b64a7ba626fd946d8f9d6d191467545b092015e
    run: |
      archive="$RUNNER_TEMP/gh.tar.gz"
      curl -fsSL --retry 3 -o "$archive" https://github.com/cli/cli/releases/download/v2.83.2/gh_2.83.2_linux_amd64.tar.gz
      echo "$SHA256  $archive" | sha256sum -c -
      mkdir -p "$RUNNER_TEMP/gh-cli"
      tar -xzf "$archive" -C "$RUNNER_TEMP/gh-cli" --strip-components=1
      echo "$RUNNER_TEMP/gh-cli/bin" >> "$GITHUB_PATH"
      # gh-aw looks for its own program on PATH, or for one that all users may run; the umask here is 0077
      echo "$HOME/.local/share/gh/extensions/gh-aw" >> "$GITHUB_PATH"

network:
  allowed: [defaults, github, llm-api.amd.com]

safe-outputs:
  report-failure-as-issue: false
  github-app:
    client-id: ${{ vars.SHEPHERD_APP_ID }}
    private-key: ${{ secrets.SHEPHERD_APP_PRIVATE_KEY }}
  threat-detection:
    runs-on: aklr-cpu

jobs:
  detection:
    timeout-minutes: 20
    pre-steps:
      # ci's jobs run in containers as root on the same machines, and only root can delete what they leave. A gh-aw job leaves
      # its folders too, and where aw-prompts is left, gh-aw copies the next prompt into it, not over it. The image is one
      # gh-aw pulls anyway
      - name: Start without what earlier jobs left
        run: |
          [[ "$GITHUB_WORKSPACE" == "$RUNNER_WORKSPACE"/* ]] || { echo "::error::unexpected workspace $GITHUB_WORKSPACE"; exit 1; }
          docker run --rm --network none --user 0 --entrypoint sh \
            -v "$GITHUB_WORKSPACE:/workspace" -v "$RUNNER_TEMP/gh-aw:/gh-aw" \
            ghcr.io/github/gh-aw-firewall/squid:0.30.2@sha256:2a78e543c1cdce11e7970d87aab8c2c9320991308d22ff222f2c23cefdd0de1f \
            -c 'find /workspace -mindepth 1 -delete && cd /gh-aw && rm -rf agent aw-prompts home sandbox'
      # aklr-cpu has none, and gh-aw installs its sandbox with it
      - name: Install gh
        env:
          SHA256: ca6e7641214fbd0e21429cec4b64a7ba626fd946d8f9d6d191467545b092015e
        run: |
          archive="$RUNNER_TEMP/gh.tar.gz"
          curl -fsSL --retry 3 -o "$archive" https://github.com/cli/cli/releases/download/v2.83.2/gh_2.83.2_linux_amd64.tar.gz
          echo "$SHA256  $archive" | sha256sum -c -
          mkdir -p "$RUNNER_TEMP/gh-cli"
          tar -xzf "$archive" -C "$RUNNER_TEMP/gh-cli" --strip-components=1
          echo "$RUNNER_TEMP/gh-cli/bin" >> "$GITHUB_PATH"
---
