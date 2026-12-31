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
  # ci's jobs run in containers as root on the same machines, and only root can delete what they leave
  - name: Start from an empty workspace
    run: |
      [[ "$GITHUB_WORKSPACE" == "$RUNNER_WORKSPACE"/* ]] || { echo "::error::unexpected workspace $GITHUB_WORKSPACE"; exit 1; }
      docker run --rm --network none -v "$GITHUB_WORKSPACE:/workspace" \
        public.ecr.aws/docker/library/busybox:1.37@sha256:5b0da975d434fb4475a57a353c505122dffbe8b066b7414a3a4391e20bc41028 \
        find /workspace -mindepth 1 -delete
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
      # ci's jobs run in containers as root on the same machines, and only root can delete what they leave
      - name: Start from an empty workspace
        run: |
          [[ "$GITHUB_WORKSPACE" == "$RUNNER_WORKSPACE"/* ]] || { echo "::error::unexpected workspace $GITHUB_WORKSPACE"; exit 1; }
          docker run --rm --network none -v "$GITHUB_WORKSPACE:/workspace" \
            public.ecr.aws/docker/library/busybox:1.37@sha256:5b0da975d434fb4475a57a353c505122dffbe8b066b7414a3a4391e20bc41028 \
            find /workspace -mindepth 1 -delete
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
