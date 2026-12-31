______________________________________________________________________

## name: release-prep description: > Prepare release artifacts, release notes, pyproject.toml version sync, GitHub release descriptions, and commit metadata derived from branch name.

# Release Prep Skill

Use this skill when cutting a release, updating version metadata, generating
release documentation, and preparing commit metadata.

## Version Derivation

The release version is derived directly from the current git branch:

```powershell
$branch = git branch --show-current
# Matches: feature/v1.1.3, release/1.1.3, v1.1.3, 1.1.3
if ($branch -match '(?<version>v?\d+\.\d+\.\d+)$') {
    $version = $Matches.version
    if (-not $version.StartsWith('v')) { $version = "v$version" }
    $rawVersion = $version.TrimStart('v')
} else {
    throw "Branch name must end with semantic version, e.g. release/v1.1.3 or feature/1.1.3"
}
```

## Release Workflow

### 1. Update Project Version

Update `pyproject.toml` `[project] version = "$rawVersion"` to match the branch
version.

### 2. Review All Changes Since Base

```powershell
$base = git merge-base HEAD main 2>$null
if (-not $base) { $base = git merge-base HEAD master }
git log --oneline "$base..HEAD"
git diff --stat "$base..HEAD"
```

### 3. Generate Release Documentation

Create two release docs under `docs/releases/`:

1. **Full Release Notes**: `docs/releases/v{version}.md`

   - Comprehensive internal notes: all changes, quality gates, architectural
     notes.

1. **GitHub Release Description**: `docs/releases/v{version}_github_description.md`

   - Concise public-facing body used verbatim as the GitHub Release body.
   - Naming convention: `v{N.N.N}_github_description.md` (underscore, no
     hyphen).
   - **Do not start the file with an `#` H1 title.** `release.yml` pins the
     release title to the bare tag (`name: ${{ github.ref_name }}`), so the
     page already reads `vX.Y.Z`; a leading H1 renders as a second, oversized
     title. Open with the summary paragraph and use `##` for sections.
   - If this file exists when the `v{version}` tag is pushed, the
     `.github/workflows/release.yml` workflow picks it up automatically and
     uses it as the release body. If absent, the workflow falls back to
     GitHub's auto-generated release notes.

### 4. Sync Documentation & Agents

- Update `README.md` version references and badges if needed.
- Update `AGENTS.md` and architecture notes.
- Verify skill documentation consistency.

### 5. Validate Full Pipeline

```powershell
.\run_local_pipeline.ps1
```

### 5.5. Author Commit Title and Detailed Description

Before committing, write a **conventional commit** with:

- **Title** (≤ 72 chars): `release: vX.Y.Z – <one-line summary of biggest change>`
- **Detailed description**: multiline body covering:
  - What changed (features, fixes, refactors)
  - Cross-platform / CI/CD improvements
  - Quality gate results (coverage %, linter grades)
  - Breaking changes (if any) prefixed with `BREAKING CHANGE:`

Template:

```text
release: vX.Y.Z – <summary>

## What's new
- ...

## Cross-platform & CI
- ...

## Quality gates
- Coverage: XX.X% (threshold ≥ 90%)
- Linters: ✅ zero warnings
- Type checkers: ✅ zero errors
- Radon complexity: ✅ A-grade (CC ≤ 5); project complexity threshold: Radon grade A (CC 1-5)

## Breaking changes
<!-- Choose one of the following and remove the other: -->
- None
<!-- OR (standalone footer, no list marker):
BREAKING CHANGE: <description>

Alternatively use the title notation: release!: vX.Y.Z – <summary>
-->
```

Stage every release file, then **decide amend vs. new commit before
running any commit command**:

```bash
poetry check --lock
git add -A -- pyproject.toml poetry.lock pytest.ini docs/ README.md AGENTS.md \
  .agents/ .agent/ .github/ docker/ tests/ modules/ auto_subtitle.py auto_subtitle_tui.py \
  install_dependencies.sh install_dependencies.ps1 \
  run_local_pipeline.ps1 run_local_pipeline.sh start.sh .dockerignore
git diff --cached --stat
```

### 5.6. Commit: Amend the Existing Release Commit or Create a New One

Exactly one of the two paths below runs. Evaluate the conditions first:

- `HEAD` **is the release commit** for this version (`git log -1 --format=%s`
  shows it — e.g. a placeholder `vX.Y.Z` made while iterating). `git commit --amend` can only rewrite `HEAD`; with other commits on top it would rewrite
  unrelated work.
- `HEAD` **has not been pushed** (`git branch -r --contains HEAD` prints
  nothing).

**Both true → amend**, so the branch carries exactly one release commit with
the full title and detailed description from 5.5:

```bash
git commit --amend -m "release: vX.Y.Z – <summary>" -m "<detailed body>"
git log -1 --stat
```

**Otherwise → normal commit** with the same title and body (the PR is
squash-merged, so a follow-up commit is fine):

```bash
git commit -m "release: vX.Y.Z – <summary>" -m "<detailed body>"
git log -1 --stat
```

Never leave the release changes staged but uncommitted, and never tag before
this step has produced a commit.

### 6. Commit and Tag

Prepare clear, descriptive commit messages summarising the release features,
performance improvements, bug fixes, and test coverage enhancements.

Push the version tag to trigger the automated release:

```powershell
git tag v$rawVersion
git push origin v$rawVersion
```

The `.github/workflows/release.yml` workflow will then:

1. Validate the tag matches `pyproject.toml` version.
1. Detect `docs/releases/v{version}_github_description.md`.
1. Create the GitHub Release with the authored description as the body.
