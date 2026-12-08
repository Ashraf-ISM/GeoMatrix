#!/bin/bash

# ==========================================
# GeoForge - GitHub Upload Script
# Repository: Ashraf-ISM/GeoForge
# Branch: Well-log
# ==========================================

BRANCH="Well-log"
REMOTE="origin"

# Move to repository root
REPO_ROOT=$(git rev-parse --show-toplevel 2>/dev/null)

if [ -z "$REPO_ROOT" ]; then
    echo "Error: Not inside a Git repository."
    exit 1
fi

cd "$REPO_ROOT" || exit 1

echo "=========================================="
echo "       GeoMatrix GitHub Upload"
echo "=========================================="

# Verify remote
if ! git remote get-url "$REMOTE" >/dev/null 2>&1; then
    echo "Error: Remote '$REMOTE' not configured."
    exit 1
fi

# Fetch latest remote information
echo "[1/5] Fetching remote changes..."
git fetch "$REMOTE" || exit 1

# Switch to target branch
echo "[2/5] Switching to $BRANCH..."

if git show-ref --verify --quiet "refs/heads/$BRANCH"; then
    git switch "$BRANCH" || exit 1

elif git show-ref --verify --quiet "refs/remotes/$REMOTE/$BRANCH"; then
    git switch --track -c "$BRANCH" "$REMOTE/$BRANCH" || exit 1

else
    git switch -c "$BRANCH" || exit 1
fi

# Stage all changes
echo "[3/5] Staging changes..."
git add -A

# Check for changes
if git diff --cached --quiet; then
    echo "No changes to upload."
    exit 0
fi

# Display staged changes
echo ""
echo "Files ready to upload:"
git status --short

# Ask for commit message
echo ""
read -rp "Enter commit message: " COMMIT_MSG

if [ -z "$COMMIT_MSG" ]; then
    echo "Error: Commit message cannot be empty."
    exit 1
fi

# Commit changes
echo "[4/5] Creating commit..."
git commit -m "$COMMIT_MSG" || exit 1

# Push to GitHub
echo "[5/5] Uploading to GitHub..."
git push -u "$REMOTE" "$BRANCH" || exit 1   

echo ""
echo "=========================================="
echo "       Upload Successful!"
echo "=========================================="
echo "Repository: Ashraf-ISM/GeoMatrix"
echo "Branch: $BRANCH"
echo "Commit: $COMMIT_MSG"
echo ""
echo "https://github.com/Ashraf-ISM/GeoForge/tree/Well-log"