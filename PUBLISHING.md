# Publish Rummy 500 to customjack

The local branch is `main`. Its commits include the code, tests, report, supporting results and a manual GitHub Pages workflow. Build products, caches and neural checkpoints are excluded. The report is a self-contained snapshot. Running simulations does not refresh the HTML.

## 1. Open the project

On the original machine, use the existing repository.

```sh
cd /home/jack/python_projects/rummy500_monte_carlo
git status
git log --oneline
git remote -v
```

If you moved to a different machine, download the Git bundle and **use this block instead** from the folder containing the bundle. The bundle holds the full commit history.

```sh
git clone rummy500_monte_carlo.bundle rummy500_monte_carlo
cd rummy500_monte_carlo
git remote set-url origin git@github-customjack:customjack/rummy500_monte_carlo.git
git remote -v
```

Check that origin points to `git@github-customjack:customjack/rummy500_monte_carlo.git`. A bundle preserves the commits but does not transfer repository-local account settings.

## 2. Create an empty repository

Sign in to GitHub as **customjack** and [create a repository](https://github.com/new). Select owner **customjack** and name it **rummy500_monte_carlo**. Choose private for personal storage or public to share all tracked files. Leave the README, license and gitignore options unchecked. The local project already has commit history.

If the repository already exists, check its contents first. If the remote contains work, stop and reconcile histories before pushing. Avoid force-pushing.

## 3. Push the commits

On the original machine, the SSH alias `github-customjack` selects the personal GitHub key. The default `github.com` host selects a different account. On another machine, define the same alias in `~/.ssh/config` with `HostName github.com`, `User git`, `IdentitiesOnly yes` and an `IdentityFile` pointing to your customjack key.

Run `ssh -T git@github-customjack` and confirm that GitHub greets **customjack**. If you see another username or a permission error, configure SSH to use a key registered to customjack before pushing.

```sh
git push --dry-run origin main
git push --set-upstream origin main
git rev-parse HEAD
git ls-remote origin refs/heads/main
```

Check that the last two commands print the same commit ID. Visit [the repository](https://github.com/customjack/rummy500_monte_carlo) to confirm. If Git refuses the workflow file, use credentials with permission to write GitHub Actions workflows. Never put a token into a tracked file.

## 4. Optional — publish the interactive page

This is separate from pushing the repository. The workflow runs only when you start it. Treat the website as public, including the simulation data embedded in the HTML. GitHub Pages availability for private repositories depends on your plan. You can always open the downloaded HTML locally.

1. In the repository, open **Settings → Pages**. Under **Build and deployment**, choose **GitHub Actions** as the source.
2. Open **Actions → Publish Rummy 500 report → Run workflow**. Choose **main** and start it.
3. Check the deployment link in the successful run. The expected default URL is [customjack.github.io/rummy500_monte_carlo/](https://customjack.github.io/rummy500_monte_carlo/).

The workflow copies only `Rummy-500-Report.html` to the website as `index.html`. For later updates, commit and push the revised HTML and run the workflow again. See GitHub’s [Pages publishing settings](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site) and [custom Pages workflows](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages).
