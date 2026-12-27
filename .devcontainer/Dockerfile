# Development image: runtime dependencies plus development tools.
FROM python:3.12-slim-trixie

# git and ssh are used from inside the container by VS Code
RUN apt-get update \
    && apt-get install -y --no-install-recommends git openssh-client \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /tmp/requirements

# Each list is copied just before its install, so changing a development
# tool does not reinstall PyTorch
COPY requirements.txt ./
RUN pip install --no-cache-dir --require-hashes -r requirements.txt
COPY requirements-dev.txt ./
RUN pip install --no-cache-dir --require-hashes -r requirements-dev.txt

# Same uid as the default WSL2 user, so files are not owned by root
RUN useradd --create-home --uid 1000 --shell /bin/bash dev
USER dev
