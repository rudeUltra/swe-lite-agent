# One image per dummy task: the buggy repo committed at /testbed (same layout as SWE-bench).
# Build context = the task directory (built by scripts/build_dummy_images.py).
ARG BASE_IMAGE=swe-lite-dummy-base:latest
FROM ${BASE_IMAGE}
COPY repo/ /testbed/
# Fixed author/committer/date => identical commit hash on every rebuild (stable base_commit).
RUN git init -q -b main /testbed \
 && git -C /testbed add -A \
 && GIT_AUTHOR_NAME=swe-lite GIT_AUTHOR_EMAIL=swe-lite@localhost \
    GIT_AUTHOR_DATE="2000-01-01T00:00:00Z" \
    GIT_COMMITTER_NAME=swe-lite GIT_COMMITTER_EMAIL=swe-lite@localhost \
    GIT_COMMITTER_DATE="2000-01-01T00:00:00Z" \
    git -C /testbed commit -q -m "base"
