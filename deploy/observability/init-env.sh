#!/bin/sh
set -eu

cd "$(dirname "$0")"
if [ -e .env ]; then
    printf '%s\n' '.env already exists.'
    exit 0
fi

postgres_password=$(openssl rand -hex 24)
clickhouse_password=$(openssl rand -hex 24)
redis_password=$(openssl rand -hex 24)
minio_password=$(openssl rand -hex 24)
salt=$(openssl rand -hex 16)
encryption_key=$(openssl rand -hex 32)
nextauth_secret=$(openssl rand -hex 32)
public_key=$(openssl rand -hex 16)
secret_key=$(openssl rand -hex 24)
admin_password=$(openssl rand -hex 20)

umask 077
(
    set -C
    printf '%s\n' \
        "POSTGRES_PASSWORD=$postgres_password" \
        "CLICKHOUSE_PASSWORD=$clickhouse_password" \
        "REDIS_PASSWORD=$redis_password" \
        "MINIO_ROOT_PASSWORD=$minio_password" \
        "LANGFUSE_SALT=$salt" \
        "LANGFUSE_ENCRYPTION_KEY=$encryption_key" \
        "LANGFUSE_NEXTAUTH_SECRET=$nextauth_secret" \
        "LANGFUSE_PUBLIC_KEY=pk-lf-$public_key" \
        "LANGFUSE_SECRET_KEY=sk-lf-$secret_key" \
        "LANGFUSE_ADMIN_PASSWORD=$admin_password" > .env
)
printf '%s\n' 'Created .env with local credentials.'
