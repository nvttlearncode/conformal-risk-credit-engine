#!/usr/bin/env bash
# Publish a clean main checkout with GitHub CLI and follow its CI run.
set -euo pipefail
cd "$(dirname "$0")"
repo=nvttlearncode/conformal-risk-credit-engine
[[ "$(gh api user --jq .login)" == nvttlearncode ]] || { echo "Sign into gh as nvttlearncode"; exit 1; }
[[ "$(git branch --show-current)" == main && -z "$(git status --porcelain)" ]] || { echo "A clean main checkout is required"; exit 1; }
if ! gh repo view "$repo" --json name >/dev/null 2>&1; then
    gh repo create "$repo" --public --description "Conformal credit stress testing with online loss control, fair RAROC optimization and Basel III IRB capital"
fi
[[ "$(gh repo view "$repo" --json visibility --jq .visibility)" == PUBLIC ]]
gh repo edit "$repo" --add-topic credit-risk,conformal-prediction,basel-iii,algorithmic-fairness,portfolio-optimization,python
git -c credential.helper= -c 'credential.helper=!gh auth git-credential' push "https://github.com/$repo.git" main:main
commit=$(git rev-parse HEAD)
for attempt in {1..30}; do
    run=$(gh run list -R "$repo" --commit "$commit" --json databaseId --jq '.[0].databaseId // empty')
    if [[ -n "$run" ]]; then
        echo "https://github.com/$repo/actions/runs/$run"
        while true; do
            result=$(gh api "repos/$repo/actions/runs/$run" --jq '.conclusion // "pending"')
            case "$result" in
                success) echo "CI passed"; exit 0 ;;
                pending) sleep 10 ;;
                *) echo "CI ended with $result" >&2; exit 1 ;;
            esac
        done
    fi
    sleep 4
done
echo "No Actions run found for $commit" >&2
exit 1
