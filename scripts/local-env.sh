# Source from the repository root after setting VP_LOCAL_PASSWORD.
# A URL-safe password also works in DATABASE_URL.
case ${VP_LOCAL_PASSWORD:-} in
    ''|*[!a-zA-Z0-9_-]*) echo "Set VP_LOCAL_PASSWORD to a URL-safe development password" >&2; return 1 ;;
esac
export AWS_ACCESS_KEY_ID=vitrapulse AWS_SECRET_ACCESS_KEY="$VP_LOCAL_PASSWORD"
export AWS_REGION=us-east-1 AWS_EC2_METADATA_DISABLED=true
export VP_DATABASE_URL="postgresql://vitrapulse:${VP_LOCAL_PASSWORD}@127.0.0.1:${VP_POSTGRES_PORT:-55432}/vitrapulse"
export VP_S3_ENDPOINT="http://127.0.0.1:${VP_OBJECT_PORT:-59000}"
export VP_BUCKET=${VP_BUCKET:-vitrapulse-originals}
export VP_BUNDLE=${VP_BUNDLE:-artifacts/local/fixture.pt}
