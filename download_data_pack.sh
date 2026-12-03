#!/bin/bash

# Get the directory of the script
SCRIPT_DIR=$(dirname "$(realpath "$0")")

# Base URL
BASE_URL="https://huggingface.co/datasets/karpathy/llmc-starter-pack/resolve/main/"

# Directory paths based on script location
SAVE_DIR_PARENT="$SCRIPT_DIR/data"
SAVE_DIR_TINY="$SCRIPT_DIR/data/tinyshakespeare"
SAVE_DIR_HELLA="$SCRIPT_DIR/data/hellaswag"

# Proxy for every network request of this script. Empty means "connect directly".
# Priority: --proxy > HTTPS_PROXY/https_proxy > HTTP_PROXY/http_proxy > ALL_PROXY/all_proxy
PROXY_URL=""
NO_PROXY_FLAG=0

usage() {
    cat <<'EOF'
Download the GPT-2 starter data pack.

Usage: bash download_data_pack.sh [options]

Options:
  -p, --proxy <url|port>  Download through a proxy. Accepted forms:
                            -p 7890                     # -> http://127.0.0.1:7890
                            -p http://127.0.0.1:7890
                            -p socks5://127.0.0.1:7891
                            -p http://user:pass@127.0.0.1:7890
      --no-proxy          Ignore any proxy from the environment and connect directly
  -h, --help              Show this help and exit

Environment:
  When --proxy is not given, HTTPS_PROXY / HTTP_PROXY / ALL_PROXY (or their
  lowercase variants) are used if set. NO_PROXY is always honoured by curl.
  The resolved proxy is exported, so curl and any other tool spawned by this
  script (wget, git, ...) picks it up automatically.

Examples:
  bash download_data_pack.sh --proxy 7890
  HTTPS_PROXY=http://127.0.0.1:7890 bash download_data_pack.sh
EOF
}

# ------------------------------- arguments -------------------------------
while [[ $# -gt 0 ]]; do
    case "$1" in
        -p|--proxy)
            if [[ -z "${2:-}" ]]; then
                echo "error: $1 requires a value, e.g. --proxy http://127.0.0.1:7890" >&2
                exit 1
            fi
            PROXY_URL="$2"
            shift 2
            ;;
        -p=*|--proxy=*)
            PROXY_URL="${1#*=}"
            shift
            ;;
        --no-proxy)
            NO_PROXY_FLAG=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "error: unknown option: $1" >&2
            echo >&2
            usage >&2
            exit 1
            ;;
    esac
done

if [[ "$NO_PROXY_FLAG" -eq 1 && -n "$PROXY_URL" ]]; then
    echo "error: --no-proxy cannot be combined with --proxy" >&2
    exit 1
fi

# Fall back to the proxy environment variables the user may already have set.
if [[ "$NO_PROXY_FLAG" -eq 1 ]]; then
    PROXY_URL=""
elif [[ -z "$PROXY_URL" ]]; then
    PROXY_URL="${HTTPS_PROXY:-${https_proxy:-${HTTP_PROXY:-${http_proxy:-${ALL_PROXY:-${all_proxy:-}}}}}}"
fi

# Shorthand: "-p 7890" means "http://127.0.0.1:7890".
if [[ -n "$PROXY_URL" && "$PROXY_URL" =~ ^[0-9]+$ ]]; then
    PROXY_URL="http://127.0.0.1:${PROXY_URL}"
fi

# Export it, so curl *and* any other network tool started below uses the same proxy.
if [[ -n "$PROXY_URL" ]]; then
    export HTTP_PROXY="$PROXY_URL" HTTPS_PROXY="$PROXY_URL" ALL_PROXY="$PROXY_URL"
    export http_proxy="$PROXY_URL" https_proxy="$PROXY_URL" all_proxy="$PROXY_URL"
    echo "Using proxy: $PROXY_URL"
else
    echo "No proxy configured, connecting directly."
fi

# Create the directories if they don't exist
mkdir -p "$SAVE_DIR_TINY"
mkdir -p "$SAVE_DIR_HELLA"

# Files to download
FILES=(
    "gpt2_124M.bin"
    "gpt2_124M_bf16.bin"
    "gpt2_124M_debug_state.bin"
    "gpt2_tokenizer.bin"
    "tiny_shakespeare_train.bin"
    "tiny_shakespeare_val.bin"
    "hellaswag_val.bin"
)

# Parallel workers can't report back through variables, so they talk through files:
# one marker per failed file, plus a log that holds curl's own message.
WORK_DIR=$(mktemp -d)
FAIL_DIR="$WORK_DIR/failed"
LOG_DIR="$WORK_DIR/logs"
mkdir -p "$FAIL_DIR" "$LOG_DIR"
trap 'rm -rf "$WORK_DIR"' EXIT

# Function to download files to the appropriate directory
download_file() {
    local FILE_NAME=$1
    local FILE_URL="${BASE_URL}${FILE_NAME}?download=true"
    local FILE_PATH

    # Determine the save directory based on the file name
    if [[ "$FILE_NAME" == tiny_shakespeare* ]]; then
        FILE_PATH="${SAVE_DIR_TINY}/${FILE_NAME}"
    elif [[ "$FILE_NAME" == hellaswag* ]]; then
        FILE_PATH="${SAVE_DIR_HELLA}/${FILE_NAME}"
    else
        FILE_PATH="${SAVE_DIR_PARENT}/${FILE_NAME}"
    fi

    # Empty array when no proxy is set: curl then goes direct (NO_PROXY still applies).
    local proxy_args=()
    if [[ -n "${PROXY_URL:-}" ]]; then
        proxy_args=(--proxy "$PROXY_URL")
    fi

    # Two things keep the output readable when several of these run at once:
    #   1. -sS. Progress meters are drawn with bare '\r', and N of them on one
    #      terminal overwrite each other character by character. -S keeps the
    #      error text that plain -s would swallow.
    #   2. curl's stderr goes to a per-file log instead of the terminal. curl
    #      writes its message in several small pieces, so parallel failures would
    #      interleave letter by letter. Each log is echoed in one piece below.
    local started_at=$SECONDS
    local err_log="$LOG_DIR/${FILE_NAME}.log"
    echo "Downloading $FILE_NAME ..."
    if curl -sS -f -L \
            --retry 3 --retry-delay 2 \
            --connect-timeout 30 \
            "${proxy_args[@]}" \
            -o "$FILE_PATH" "$FILE_URL" 2>"$err_log"; then
        local size_mb
        size_mb=$(awk -v b="$(wc -c < "$FILE_PATH")" 'BEGIN { printf "%.1f", b / 1048576 }')
        echo "Downloaded $FILE_NAME (${size_mb} MB, $((SECONDS - started_at))s) to $FILE_PATH"
        # curl only writes here on a retry/warning; print it as one block
        [[ -s "$err_log" ]] && cat "$err_log"
        rm -f "$err_log"
    else
        local status=$?
        rm -f "$FILE_PATH" # never leave a truncated file / HTML error page behind
        {
            echo "    curl exit code $status"
            [[ -s "$err_log" ]] && sed 's/^/    /' "$err_log"
        } > "$FAIL_DIR/${FILE_NAME}.failed"
        rm -f "$err_log"
        echo "error: failed to download $FILE_NAME" >&2
        return "$status"
    fi
}

# Export the function so it's available in subshells
export -f download_file

# Generate download commands
download_commands=()
for FILE in "${FILES[@]}"; do
    download_commands+=("download_file \"$FILE\"")
done

# Function to manage parallel jobs in increments of a given size
run_in_parallel() {
    local batch_size=$1
    shift
    local i=0
    local command

    for command; do
        eval "$command" &
        ((i = (i + 1) % batch_size))
        if [ "$i" -eq 0 ]; then
            wait
        fi
    done

    # Wait for any remaining jobs to finish
    wait
}

# Run the download commands in parallel in batches of 6
run_in_parallel 6 "${download_commands[@]}"

# Report failures from a single process, so parallel workers cannot interleave.
failed_markers=()
for marker in "$FAIL_DIR"/*.failed; do
    [[ -e "$marker" ]] || continue
    failed_markers+=("$marker")
done

if [[ ${#failed_markers[@]} -gt 0 ]]; then
    echo >&2
    echo "Some files could not be downloaded:" >&2
    for marker in "${failed_markers[@]}"; do
        echo "  - $(basename "$marker" .failed)" >&2
        cat "$marker" >&2
    done
    if [[ -n "${PROXY_URL:-}" ]]; then
        echo >&2
        echo "These requests used proxy $PROXY_URL -- check that it is running and can reach huggingface.co." >&2
    fi
    exit 1
fi

echo "All files downloaded and saved in their respective directories"
