#!/bin/sh
set -eu

cd "$(dirname "$0")"
if [ -e .env ]; then
    printf '%s\n' '.env already exists.'
    exit 0
fi

password=$(openssl rand -hex 24)
umask 077
(
    set -C
    printf '%s\n' \
        "HARNESS_DOCUMENTS_PASSWORD=$password" \
        "HARNESS_DOCUMENTS_DSN=postgresql://harness_documents:$password@127.0.0.1:15432/harness_documents" > .env
)
printf '%s\n' 'Created .env with local document database credentials.'
