ARG RUNNER_VERSION=2.338.2
FROM ghcr.io/actions/actions-runner:${RUNNER_VERSION}

ARG GH_VERSION=2.63.2
ARG COMPOSE_VERSION=2.32.4

USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3-venv python3-yaml iptables \
    && rm -rf /var/lib/apt/lists/* \
    && curl -fsSL "https://github.com/cli/cli/releases/download/v${GH_VERSION}/gh_${GH_VERSION}_linux_amd64.tar.gz" \
        | tar -xz -C /usr/local/bin --strip-components=2 "gh_${GH_VERSION}_linux_amd64/bin/gh" \
    && mkdir -p /usr/local/lib/docker/cli-plugins \
    && curl -fsSL -o /usr/local/lib/docker/cli-plugins/docker-compose \
        "https://github.com/docker/compose/releases/download/v${COMPOSE_VERSION}/docker-compose-linux-x86_64" \
    && chmod +x /usr/local/lib/docker/cli-plugins/docker-compose \
    && install -d -o runner -g runner /var/tmp/shepherd
COPY --chmod=755 entrypoint.sh /entrypoint.sh

VOLUME ["/var/lib/docker", "/var/tmp/shepherd"]
USER runner
ENTRYPOINT ["/entrypoint.sh"]
