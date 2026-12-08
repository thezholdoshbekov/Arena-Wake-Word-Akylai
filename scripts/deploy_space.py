"""Deploy the Akylai Arena to the Hugging Face Hub: a results dataset + a static Space.

Run this ONCE you are logged in to HF (``huggingface-cli login`` or ``export HF_TOKEN=...``) with
write access to the target org. It is idempotent -- re-running updates the files in place.

  python scripts/deploy_space.py                         # create/update both, under KaniTTS-research-team
  python scripts/deploy_space.py --org my-org            # use a different org
  python scripts/deploy_space.py --no-space              # only (re)upload submissions to the results dataset

Layout it creates:
  <org>/akylai-arena-results   (dataset)  submissions/<tag>.json   <- every results/*.json
  <org>/akylai-arena           (space, static)  index.html README.md (+ app.py for local Gradio use)
"""
import os
import sys
import glob
import argparse

from huggingface_hub import HfApi


def main():
    ap = argparse.ArgumentParser(description="deploy the akylai arena (results dataset + Gradio Space)")
    ap.add_argument("--org", default="KaniTTS-research-team", help="HF org/user to publish under")
    ap.add_argument("--results-name", default="akylai-arena-results")
    ap.add_argument("--space-name", default="akylai-arena")
    ap.add_argument("--results-dir", default="results", help="local dir of results/*.json to seed submissions/")
    ap.add_argument("--space-dir", default="space", help="local dir with the Space files")
    ap.add_argument("--no-space", action="store_true", help="only (re)upload submissions to the results dataset")
    ap.add_argument("--private", action="store_true", help="create repos private (default public)")
    args = ap.parse_args()

    token = os.getenv("HF_TOKEN")
    api = HfApi(token=token)
    try:
        who = api.whoami()["name"]
        print(f"logged in as: {who}", flush=True)
    except Exception as e:
        sys.exit(f"not authenticated -- run `huggingface-cli login` or set HF_TOKEN first ({e})")

    results_repo = f"{args.org}/{args.results_name}"
    space_repo = f"{args.org}/{args.space_name}"

    # 1) results dataset: one json per submission under submissions/
    print(f"\n[1/2] results dataset -> {results_repo}", flush=True)
    api.create_repo(results_repo, repo_type="dataset", private=args.private, exist_ok=True)
    jsons = sorted(glob.glob(os.path.join(args.results_dir, "*.json")))
    if not jsons:
        print(f"  [warn] no {args.results_dir}/*.json to seed (board will be empty until a PR lands)", flush=True)
    for p in jsons:
        api.upload_file(
            path_or_fileobj=p, path_in_repo=f"submissions/{os.path.basename(p)}",
            repo_id=results_repo, repo_type="dataset",
            commit_message=f"seed submission: {os.path.basename(p)}",
        )
        print(f"  uploaded submissions/{os.path.basename(p)}", flush=True)

    if args.no_space:
        print("\ndone (dataset only).", flush=True)
        return

    # 2) static Space (free for orgs; index.html ranks the submissions client-side)
    print(f"\n[2/2] static Space -> {space_repo}", flush=True)
    api.create_repo(space_repo, repo_type="space", space_sdk="static", private=args.private, exist_ok=True)
    api.upload_folder(
        folder_path=args.space_dir, repo_id=space_repo, repo_type="space",
        commit_message="deploy akylai arena leaderboard Space",
        ignore_patterns=["__pycache__/*", "*.pyc", ".DS_Store"],
    )
    print(f"  uploaded {args.space_dir}/ -> {space_repo}", flush=True)
    print(f"\ndone.\n  dataset: https://huggingface.co/datasets/{results_repo}"
          f"\n  space:   https://huggingface.co/spaces/{space_repo}", flush=True)


if __name__ == "__main__":
    main()
