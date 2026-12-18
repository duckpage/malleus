//! The models directory: the `.malleus` files this machine reads, the ones the `duckpage` channel publishes on
//! huggingface.co, and the verbs that move a file from one to the other.
//!
//! One directory for everything. `pull` writes into it; `list`, `show`, `verify` and `remove` read it; `serve` and
//! `run` load from it. It is `--dir`, else `MALLEUS_MODELS_DIR`, else `$XDG_DATA_HOME/malleus/models` — the same
//! resolution for every one of them, so there is one place to put a file. A `.malleus` copied in by hand is a model
//! like the others; what a file pulled from the channel has and a copied one does not is its sidecar `<file>.json`,
//! which records the repo, the revision and the sha256 the file must have. `list` shows both, `verify` checks a
//! copied file against whatever hash is known.
//!
//! This is the only module that opens a network connection, and only `list`, `pull` and `verify --remote` reach it:
//! `serve` and `run` take a **shared lock** on the file they load instead, and `remove` (or a `pull` that would
//! replace a file) takes it exclusively and refuses a model a running server has open.

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, File, OpenOptions};
use std::io::{IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// The owner whose channel we pull from. Not a parameter: this CLI only ever fetches our own models.
const OWNER: &str = "duckpage";
/// Where the channel lives. `MALLEUS_HUB` overrides it, for a mirror and for the tests.
const HUB: &str = "https://huggingface.co";
/// The extension a model file has, and the one the channel publishes.
const EXT: &str = "malleus";

// ---- the directory, and the ids that live in it ----

/// The models directory, resolved once at startup.
#[derive(Clone, Debug)]
pub struct Layout {
    dir: PathBuf,
}

impl Layout {
    /// `--dir`, else `MALLEUS_MODELS_DIR`, else `$XDG_DATA_HOME/malleus/models`
    /// (`~/.local/share/malleus/models`; `%LOCALAPPDATA%\malleus\models` on Windows).
    pub fn resolve(flag: Option<&Path>) -> Result<Self> {
        let env = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
        // Windows has no XDG directories: its per-user data directory takes the same place.
        let data = env("XDG_DATA_HOME").or_else(|| if cfg!(windows) { env("LOCALAPPDATA") } else { None });
        Self::from_values(flag, env("MALLEUS_MODELS_DIR"), data, env("HOME"))
    }

    /// The resolution itself, with the environment passed in: a test can vary it, and every caller goes through
    /// this one function.
    fn from_values(
        flag: Option<&Path>,
        models_dir: Option<String>,
        xdg: Option<String>,
        home: Option<String>,
    ) -> Result<Self> {
        let dir = if let Some(p) = flag {
            if p.as_os_str().is_empty() {
                bail!("--dir is empty");
            }
            p.to_path_buf()
        } else if let Some(p) = models_dir {
            PathBuf::from(p)
        } else if let Some(p) = xdg {
            PathBuf::from(p).join("malleus").join("models")
        } else if let Some(p) = home {
            PathBuf::from(p)
                .join(".local")
                .join("share")
                .join("malleus")
                .join("models")
        } else {
            bail!("no models directory: pass --dir, set MALLEUS_MODELS_DIR, or set XDG_DATA_HOME or HOME");
        };
        Ok(Self { dir })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The file a model names: `<dir>/<name>.malleus`, where `<name>` is the file part of `<model>/<file>` (or the
    /// model itself), validated first so nothing a catalogue or a command line says can reach outside the directory.
    pub fn path(&self, said: &str) -> Result<PathBuf> {
        let id = local_id(said)?;
        Ok(self.dir.join(format!("{id}.{EXT}")))
    }

    /// Every `.malleus` file in the directory, sorted by name. A missing directory is an empty list: nothing has
    /// been pulled yet.
    pub fn files(&self) -> Result<Vec<PathBuf>> {
        let rd = match fs::read_dir(&self.dir) {
            Ok(rd) => rd,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(e).with_context(|| self.dir.display().to_string()),
        };
        let mut out = Vec::new();
        for e in rd {
            let p = e?.path();
            let ok = p.is_file() && p.extension().and_then(|x| x.to_str()) == Some(EXT);
            // A `.part` is a download in flight, not a model.
            if ok && !p.to_string_lossy().ends_with(".part") {
                out.push(p);
            }
        }
        out.sort();
        Ok(out)
    }

    fn sidecar(&self, file: &Path) -> PathBuf {
        with_suffix(file, "json")
    }

    /// A download in flight: `<file>.part`, next to where the model will be.
    fn part(&self, file: &Path) -> PathBuf {
        with_suffix(file, "part")
    }

    /// Creates the directory on the first `pull`, and refuses one that cannot be written.
    fn create(&self) -> Result<()> {
        fs::create_dir_all(&self.dir).with_context(|| {
            format!(
                "create the models directory {} (set --dir or MALLEUS_MODELS_DIR)",
                self.dir.display()
            )
        })
    }
}

fn with_suffix(file: &Path, ext: &str) -> PathBuf {
    let mut s = file.as_os_str().to_owned();
    s.push(".");
    s.push(ext);
    PathBuf::from(s)
}

/// The name of a model, from what a user typed: `inkling-2-mini-mls4` or `duckpage/inkling-2-mini-mls4`, with the
/// license of a single path component — no separators, no `.`/`..`, nothing that could resolve outside the models
/// directory.
pub fn model_id(said: &str) -> Result<String> {
    let id = match said.strip_prefix(&format!("{OWNER}/")) {
        Some(rest) => rest,
        None => said,
    };
    if id.is_empty() || id.len() > 200 {
        bail!("`{said}` is not a model name");
    }
    if id.starts_with('.') {
        bail!("`{said}` is not a model name: it may not start with a dot");
    }
    if !id
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
    {
        bail!("`{said}` is not a model name: letters, digits, `-`, `_` and `.` only");
    }
    Ok(id.to_string())
}

/// What a user names on the channel: a repo, `duckpage/<model>`, and optionally one file of it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Target {
    /// The repo without the owner.
    pub repo: String,
    /// The file without the extension, when one was named.
    pub file: Option<String>,
}

/// `<model>`, `<model>/<file>` or either with `duckpage/` in front; the file may carry `.malleus`. Each part is one
/// path component under the rules of `model_id`.
pub fn target(said: &str) -> Result<Target> {
    let rest = said.strip_prefix(&format!("{OWNER}/")).unwrap_or(said);
    let (repo, file) = match rest.split_once('/') {
        Some((r, f)) => (r, Some(f)),
        None => (rest, None),
    };
    let repo = model_id(repo).with_context(|| format!("`{said}`"))?;
    let file = match file {
        Some(f) => {
            let f = f.strip_suffix(&format!(".{EXT}")).unwrap_or(f);
            Some(model_id(f).with_context(|| format!("`{said}`"))?)
        }
        None => None,
    };
    Ok(Target { repo, file })
}

/// The name a model has in the models directory: the file part when one was named, else the model.
pub fn local_id(said: &str) -> Result<String> {
    let t = target(said)?;
    Ok(t.file.unwrap_or(t.repo))
}

/// The file stem of a catalogued `.malleus`: what it is called in the models directory.
fn stem(name: &str) -> &str {
    name.strip_suffix(&format!(".{EXT}")).unwrap_or(name)
}

/// The repo the channel answered for `duckpage/<asked>`: the same one, or the one it was renamed to, which must
/// still be ours and a plain name.
fn accepted_repo(asked: &str, answered: &str) -> bool {
    answered == format!("{OWNER}/{asked}")
        || answered
            .strip_prefix(&format!("{OWNER}/"))
            .is_some_and(|id| model_id(id).is_ok_and(|v| v == id))
}

/// A file name out of the channel's catalogue is untrusted input: one plain name, a model file, nothing else.
fn catalog_file(name: &str) -> Result<()> {
    let ok = name.ends_with(&format!(".{EXT}"))
        && !name.starts_with('.')
        && !name.contains('/')
        && !name.contains('\0')
        && !name.contains('\\')
        && name.len() <= 255;
    ensure!(ok, "the channel lists `{name}`, which is not a plain .{EXT} file name");
    Ok(())
}

// ---- what a pulled file is ----

/// What `pull` recorded about a file: enough to know where it came from and to check it again. Written next to the
/// model as `<file>.json`, and what makes a file *managed*.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Provenance {
    /// The channel's id, `<owner>/<model>`.
    pub repo: String,
    /// The file inside the repo (a model is one file today).
    pub file: String,
    /// The revision the file was resolved at, as the channel's commit id.
    pub revision: String,
    pub sha256: String,
    pub size: u64,
    /// When it was pulled, UTC, ISO 8601 to the second.
    pub pulled: String,
    /// The run profile the channel publishes next to the weights (`malleus.json`), at the same revision: see
    /// `profile_env`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<serde_json::Value>,
}

impl Provenance {
    fn read(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path).with_context(|| path.display().to_string())?;
        let p: Self = serde_json::from_str(&text).with_context(|| path.display().to_string())?;
        Ok(p)
    }

    fn write(&self, path: &Path) -> Result<()> {
        let text = serde_json::to_string_pretty(self)?;
        fs::write(path, text + "\n").with_context(|| path.display().to_string())
    }

    /// The provenance of a model file, when it has one.
    fn of(layout: &Layout, file: &Path) -> Option<Self> {
        Self::read(&layout.sidecar(file)).ok()
    }
}

// ---- the run profile ----

/// The file a model's repo may carry next to its weights: the settings measured for it, one section per GPU target,
/// e.g. `{"gfx1150": {"MALLEUS_SPEC_DRAFTS": "1"}, "gfx1151": {"MALLEUS_SPEC_DRAFTS": "2"}}`. `pull` stores it in
/// the sidecar; `serve`, `run` and `bench` apply the section of their GPU as defaults, under any variable already
/// set. Top-level keys that are not a `gfx*` section (a note, a date) are kept and ignored.
pub const PROFILE_FILE: &str = "malleus.json";

/// The variables a profile may set: tuning knobs only, measured per model. Nothing that opens a port, names a
/// path or a key, sizes the deployment (context, sessions) or skips a safety check.
const PROFILE_KEYS: &[&str] = &[
    "MALLEUS_SPEC_DRAFTS",
    "MALLEUS_DRAFT_PMIN",
    "MALLEUS_MTP",
    "MALLEUS_MOE_W4A4",
    "MALLEUS_MOE_Y_HALF",
    "MALLEUS_LMHEAD_W4",
    "MALLEUS_DENSE_W4A4",
    "MALLEUS_DENSE_W4A8_ACTS",
    "MALLEUS_DENSE_A4_SHAPES",
    "MALLEUS_PREFILL_GEMM",
    "MALLEUS_PREFILL_CHUNK",
    "MALLEUS_W4_MAX_T",
    "MALLEUS_D16",
    "MALLEUS_IDX_SCORE_TILE",
    "MALLEUS_IDX_SELECT",
    "MALLEUS_IDX_GROUP",
    "MALLEUS_IDX_SEL_PAR",
    "MALLEUS_GATHER_Q1",
    "MALLEUS_HCMIX_S",
    "MALLEUS_STEP_ARGMAX",
    "MALLEUS_LOOKUP",
];

/// Refuses a profile that is not an object of `gfx*` sections of known keys with scalar values.
pub fn check_profile(v: &serde_json::Value) -> Result<()> {
    let obj = v.as_object().context("the profile is not a JSON object")?;
    for (arch, sect) in obj {
        if !arch.starts_with("gfx") {
            continue;
        }
        let sect = sect
            .as_object()
            .with_context(|| format!("profile section `{arch}` is not an object"))?;
        for (k, val) in sect {
            ensure!(
                PROFILE_KEYS.contains(&k.as_str()),
                "profile section `{arch}` sets `{k}`, which a profile may not set (tuning knobs only)"
            );
            ensure!(
                val.is_string() || val.is_number() || val.is_boolean(),
                "profile `{arch}.{k}` is not a scalar"
            );
        }
    }
    Ok(())
}

/// One GPU target's section of a run profile.
pub struct Profile {
    /// The channel's repo the profile came from.
    pub repo: String,
    /// `(variable, value)` pairs.
    pub vars: Vec<(String, String)>,
}

/// The profile of a model file for one GPU target, from its sidecar, or `None` for a file without a sidecar, a
/// sidecar without a profile, or no section for `arch`.
pub fn profile_env(model: &Path, arch: &str) -> Result<Option<Profile>> {
    let side = with_suffix(model, "json");
    if !side.exists() {
        return Ok(None);
    }
    let p = Provenance::read(&side)?;
    let Some(profile) = p.profile else {
        return Ok(None);
    };
    check_profile(&profile).with_context(|| side.display().to_string())?;
    let Some(sect) = profile.get(arch).and_then(|s| s.as_object()) else {
        return Ok(None);
    };
    let pairs = sect
        .iter()
        .map(|(k, v)| {
            let v = match v {
                serde_json::Value::String(s) => s.clone(),
                serde_json::Value::Bool(b) => if *b { "1" } else { "0" }.to_string(),
                other => other.to_string(),
            };
            (k.clone(), v)
        })
        .collect();
    Ok(Some(Profile {
        repo: p.repo,
        vars: pairs,
    }))
}

// ---- huggingface.co ----

/// One file of a repo.
#[derive(Clone, Debug, Serialize)]
pub struct RemoteFile {
    pub name: String,
    pub size: u64,
    /// The LFS hash the channel publishes for this file: what a download must hash to.
    pub sha256: Option<String>,
}

/// One model of the channel.
#[derive(Clone, Debug, Serialize)]
pub struct RemoteModel {
    /// `<owner>/<model>`, as the channel names it.
    pub repo: String,
    /// `YYYY-MM-DD` of the last upload, when the API says.
    pub published: String,
    /// The commit the repo's `main` points at.
    pub revision: String,
    pub files: Vec<RemoteFile>,
    /// Whether the repo publishes a run profile (`PROFILE_FILE`) next to the weights.
    pub profile: bool,
}

impl RemoteModel {
    /// The model's name without the owner.
    fn id(&self) -> &str {
        self.repo.rsplit('/').next().unwrap_or(&self.repo)
    }

    /// How a user pulls one file of this repo: the bare name when the file is named like the repo, else
    /// `<model>/<file>`.
    fn pull_name(&self, file: &RemoteFile) -> String {
        let s = stem(&file.name);
        if s == self.id() {
            s.to_string()
        } else {
            format!("{}/{s}", self.id())
        }
    }

    /// The weights to fetch: the named file, or the repo's only `.malleus`. A repo holds every file of one model
    /// (MLS4, MLS2, banded), so with several and none named the answer lists them.
    fn pick(&self, file: Option<&str>) -> Result<&RemoteFile> {
        let malleus: Vec<&RemoteFile> = self
            .files
            .iter()
            .filter(|f| f.name.ends_with(&format!(".{EXT}")))
            .collect();
        let names = || malleus.iter().map(|f| self.pull_name(f)).collect::<Vec<_>>().join(", ");
        let one = match file {
            Some(want) => match malleus.iter().find(|f| stem(&f.name) == want) {
                Some(f) => *f,
                None => bail!("{} has no `{want}.{EXT}`; it has: {}", self.repo, names()),
            },
            None => match malleus.as_slice() {
                [one] => *one,
                [] => bail!("{} has no .{EXT} file yet", self.repo),
                _ => bail!("{} has {} files, name one: {}", self.repo, malleus.len(), names()),
            },
        };
        catalog_file(&one.name)?;
        Ok(one)
    }
}

/// The channel, as an HTTP client.
pub struct Hub {
    base: String,
    agent: ureq::Agent,
}

impl Hub {
    pub fn new() -> Result<Self> {
        let base = std::env::var("MALLEUS_HUB")
            .ok()
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| HUB.to_string());
        let base = base.trim_end_matches('/').to_string();
        ensure!(base.starts_with("https://"), "the channel must be https, not {base}");
        // Redirects are followed, but only over https and only a few of them: a download is two hops (the repo, then
        // the CDN). The timeouts are per phase and there is deliberately no global one: a model file is 15 GB and
        // more, so the body has to be allowed to stream for as long as it takes (a global timeout killed a download
        // 60 s in).
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .https_only(true)
            .max_redirects(5)
            .http_status_as_error(false)
            .timeout_connect(Some(Duration::from_secs(30)))
            .timeout_recv_response(Some(Duration::from_secs(120)))
            // A budget for one attempt at the body, not for the transfer: a model file is far larger than one
            // attempt carries at any sane speed, so `pull` treats the end of the budget as "the connection stalled",
            // drops it and resumes from what is on disk. 15 minutes is 16 GB at 18 MB/s.
            .timeout_recv_body(Some(Duration::from_secs(15 * 60)))
            .build()
            .into();
        Ok(Self { base, agent })
    }

    fn json(&self, url: &str) -> Result<serde_json::Value> {
        self.json_opt(url)?.with_context(|| format!("GET {url}: not found"))
    }

    /// The JSON at `url`, or `None` when the channel has nothing there: 404, or 401, which is what the hub answers
    /// an anonymous client for a repo that does not exist (or is private, which this CLI cannot pull either).
    fn json_opt(&self, url: &str) -> Result<Option<serde_json::Value>> {
        let mut res = self
            .agent
            .get(url)
            .header("User-Agent", "malleus")
            .call()
            .with_context(|| format!("GET {url}"))?;
        let status = res.status().as_u16();
        if status == 404 || status == 401 {
            return Ok(None);
        }
        if status != 200 {
            bail!("GET {url}: HTTP {status}");
        }
        let body = res
            .body_mut()
            .with_config()
            .limit(8 << 20)
            .read_to_vec()
            .with_context(|| format!("read {url}"))?;
        serde_json::from_slice(&body)
            .map(Some)
            .with_context(|| format!("parse {url}"))
    }

    /// The channel's catalogue: every model of ours, newest first.
    pub fn models(&self) -> Result<Vec<RemoteModel>> {
        let url = format!("{} api/models", self.base).replace(' ', "/");
        let url = format!("{url}?author={OWNER}&limit=1000");
        let list = self.json(&url)?;
        let list = list.as_array().context("the catalogue is not a JSON array")?;
        let mut out = Vec::with_capacity(list.len());
        for m in list {
            let Some(repo) = m["id"].as_str() else {
                continue;
            };
            // `author=` is a filter, not a promise: only our own repos are ever shown.
            if !repo.starts_with(&format!("{OWNER}/")) {
                continue;
            }
            out.push(RemoteModel {
                repo: repo.to_string(),
                published: published_date(m["lastModified"].as_str()),
                revision: m["sha"].as_str().unwrap_or_default().to_string(),
                files: Vec::new(),
                profile: false,
            });
        }
        out.sort_by(|a, b| b.published.cmp(&a.published).then(a.repo.cmp(&b.repo)));
        Ok(out)
    }

    /// One model with its files: sizes, and the sha256 the weights must hash to.
    pub fn model(&self, id: &str) -> Result<RemoteModel> {
        self.model_opt(id)?
            .with_context(|| format!("{OWNER}/{id} is not on the channel"))
    }

    /// `model`, or `None` when the channel has no repo of that name. A renamed repo answers with its new name (the
    /// hub redirects): that is accepted inside our own channel, and only there.
    fn model_opt(&self, id: &str) -> Result<Option<RemoteModel>> {
        let url = format!("{}/api/models/{OWNER}/{id}?blobs=true", self.base);
        let Some(m) = self.json_opt(&url)? else {
            return Ok(None);
        };
        let repo = m["id"].as_str().context("the model has no id")?.to_string();
        ensure!(
            accepted_repo(id, &repo),
            "asked for {OWNER}/{id}, the channel answered {repo}"
        );
        let revision = m["sha"].as_str().unwrap_or_default().to_string();
        if revision.is_empty() {
            bail!("{repo} has no commit id: is the repository empty?");
        }
        let mut files = Vec::new();
        let mut profile = false;
        for f in m["siblings"].as_array().into_iter().flatten() {
            let Some(name) = f["rfilename"].as_str() else {
                continue;
            };
            if name == PROFILE_FILE {
                profile = true;
                continue;
            }
            if !name.ends_with(&format!(".{EXT}")) {
                continue;
            }
            catalog_file(name)?;
            files.push(RemoteFile {
                name: name.to_string(),
                size: f["size"].as_u64().unwrap_or(0),
                sha256: f["lfs"]["sha256"].as_str().map(|s| s.to_ascii_lowercase()),
            });
        }
        Ok(Some(RemoteModel {
            repo,
            published: published_date(m["lastModified"].as_str()),
            revision,
            files,
            profile,
        }))
    }

    /// The repo of the channel that holds `<file>.malleus`: a name that is a file and not a repo (one of several
    /// files of a model, or the name a renamed repo had).
    fn holding(&self, file: &str) -> Result<Option<(RemoteModel, String)>> {
        for m in self.models()? {
            let Some(d) = self.model_opt(m.id())? else { continue };
            if d.files.iter().any(|f| stem(&f.name) == file) {
                return Ok(Some((d, file.to_string())));
            }
        }
        Ok(None)
    }

    /// One request for a file, from `first` on (`Range`), and the file's bytes after the response's status.
    fn get_file(&self, url: &str, first: u64) -> Result<(u16, ureq::Body)> {
        let mut req = self.agent.get(url).header("User-Agent", "malleus");
        if first > 0 {
            req = req.header("Range", &format!("bytes={first}-"));
        }
        let res = req.call().with_context(|| format!("GET {url}"))?;
        let status = res.status().as_u16();
        let body = res.into_body();
        Ok((status, body))
    }
}

/// Where a file of a repo at a revision lives. The revision is pinned into the URL: `main` is never asked for, so
/// what arrives is what the catalogue described.
fn resolve_url(base: &str, repo: &str, revision: &str, file: &str) -> String {
    format!("{base}/{repo}/resolve/{revision}/{file}")
}

fn published_date(last_modified: Option<&str>) -> String {
    last_modified.map(|s| s.chars().take(10).collect()).unwrap_or_default()
}

// ---- the lock: a model a server has open cannot be replaced or deleted ----

/// A shared lock on a model file, held for as long as the process reads it. `remove` and a `pull` that replaces a
/// file take it exclusively, so both refuse a file a running `serve` (or `run`) has open. The kernel drops it when
/// the process exits, crashes included.
pub struct InUse {
    _file: File,
    _path: PathBuf,
}

/// Announces that this process reads `path`, for as long as the guard lives.
pub fn lock_shared(path: &Path) -> Result<InUse> {
    let file = File::open(path).with_context(|| path.display().to_string())?;
    // A filesystem without file locks (some network mounts) is not a reason to refuse to serve: the lock is a
    // courtesy towards `remove`, not a correctness requirement for reading.
    let _ = file.lock_shared();
    Ok(InUse {
        _file: file,
        _path: path.to_path_buf(),
    })
}

/// Shared locks on every model of the directory, kept alive by the caller: what `serve` holds while it runs.
pub fn lock_all(layout: &Layout) -> Result<Vec<InUse>> {
    let mut out = Vec::new();
    for f in layout.files()? {
        out.push(lock_shared(&f)?);
    }
    Ok(out)
}

/// Fails when a process holds a lock on `path`, i.e. when a server (or a `run`) has that model open.
fn ensure_unused(path: &Path) -> Result<()> {
    if !path.exists() {
        return Ok(());
    }
    let file = File::open(path).with_context(|| path.display().to_string())?;
    match file.try_lock() {
        Ok(()) => {
            let _ = file.unlock();
            Ok(())
        }
        // Another process holds a shared lock on it.
        Err(std::fs::TryLockError::WouldBlock) => bail!(
            "{} is in use by a running serve/run: stop it, or wait for it to finish",
            path.display()
        ),
        // A filesystem that does not do locks cannot answer the question, and refusing to delete every model on it
        // would be worse than the race: go ahead.
        Err(std::fs::TryLockError::Error(_)) => Ok(()),
    }
}

// ---- hashing, sizes, time ----

pub fn sha256_file(path: &Path) -> Result<String> {
    let mut f = File::open(path).with_context(|| path.display().to_string())?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 4 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

/// A size the way the rest of the project writes them: decimal units, one decimal.
fn human(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "kB", "MB", "GB", "TB"];
    let mut v = bytes as f64;
    let mut u = 0;
    while v >= 1000.0 && u + 1 < UNITS.len() {
        v /= 1000.0;
        u += 1;
    }
    if u == 0 {
        format!("{bytes} B")
    } else {
        format!("{v:.1} {}", UNITS[u])
    }
}

/// Now, UTC, ISO 8601 to the second: the sidecar's date. No dependency for this: a civil date from the epoch is a
/// closed-form conversion.
fn iso_now() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    iso8601(secs)
}

fn iso8601(secs: u64) -> String {
    let (days, rem) = (secs / 86_400, secs % 86_400);
    // Howard Hinnant's civil_from_days: days since 1970-01-01 to a proleptic Gregorian date.
    let z = days as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        rem / 3_600,
        rem % 3_600 / 60,
        rem % 60
    )
}

// ---- the verbs ----

/// One line of `list`: what is on the channel, and what is here.
#[derive(Serialize)]
struct Listed {
    model: String,
    size: Option<u64>,
    published: String,
    /// `managed` (pulled, with a sidecar), `local` (copied in by hand) or nothing, with the size on disk.
    local: Option<String>,
    path: Option<String>,
}

/// `malleus list`: the channel's catalogue and the models directory, side by side. A channel that cannot be reached
/// is a warning, not a failure: the files here still work without a network.
pub fn list(layout: &Layout, json: bool) -> Result<()> {
    // One client for the whole listing: the catalogue, then one call per model for its sizes and its date.
    let hub = Hub::new();
    let remote = match &hub {
        Ok(h) => h.models(),
        Err(e) => Err(anyhow::anyhow!("{e:#}")),
    };
    let remote = match remote {
        Ok(m) => m,
        Err(e) => {
            eprintln!("warning: the channel could not be read ({e:#}); showing the local files only");
            Vec::new()
        }
    };
    let mut local: Vec<(String, PathBuf, u64, Option<Provenance>)> = Vec::new();
    for f in layout.files()? {
        let size = f.metadata().map(|m| m.len()).unwrap_or(0);
        let id = f
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();
        let prov = Provenance::of(layout, &f);
        local.push((id, f, size, prov));
    }
    let mut rows: Vec<Listed> = Vec::new();
    // One row per file of the channel: a repo holds every file of its model.
    let mut listed: Vec<String> = Vec::new();
    for m in &remote {
        let Some(detail) = hub.as_ref().ok().and_then(|h| h.model(m.id()).ok()) else {
            continue;
        };
        for f in detail.files.iter().filter(|f| f.name.ends_with(&format!(".{EXT}"))) {
            let id = stem(&f.name).to_string();
            let here = local.iter().find(|(lid, _, _, _)| *lid == id);
            rows.push(Listed {
                model: detail.pull_name(f),
                size: Some(f.size),
                published: detail.published.clone(),
                local: here.map(|(_, _, size, prov)| {
                    let how = if prov.is_some() { "managed" } else { "local" };
                    format!("{how} {}", human(*size))
                }),
                path: here.map(|(_, p, _, _)| p.display().to_string()),
            });
            listed.push(id);
        }
    }
    // Files that are here and not on the channel.
    for (id, path, size, prov) in &local {
        if listed.contains(id) {
            continue;
        }
        rows.push(Listed {
            model: id.clone(),
            size: None,
            published: String::new(),
            local: Some(format!(
                "{} {}",
                if prov.is_some() { "managed" } else { "local" },
                human(*size)
            )),
            path: Some(path.display().to_string()),
        });
    }
    if json {
        println!("{}", serde_json::to_string_pretty(&rows)?);
        return Ok(());
    }
    let head = format!(
        "{:<28} {:>9}  {:<10} {:<18} PATH",
        "MODEL", "SIZE", "PUBLISHED", "LOCAL"
    );
    println!("{head}");
    for r in &rows {
        println!(
            "{:<28} {:>9}  {:<10} {:<18} {}",
            r.model,
            r.size.map(human).unwrap_or_else(|| "-".into()),
            r.published,
            r.local.clone().unwrap_or_else(|| "-".into()),
            r.path.clone().unwrap_or_default()
        );
    }
    println!(
        "\n{} files of {} models on the {OWNER} channel, {} in {}",
        listed.len(),
        remote.len(),
        local.len(),
        layout.dir().display()
    );
    Ok(())
}

/// `malleus pull <model>[/<file>][@revision]`: fetch a model file of the channel into the models directory, under
/// the file's own name.
pub fn pull(layout: &Layout, said: &str, revision: Option<&str>, force: bool) -> Result<()> {
    let (name, pinned) = match said.split_once('@') {
        Some((name, rev)) => (name, Some(rev)),
        None => (said, None),
    };
    let t = target(name)?;
    let revision = pinned.or(revision);
    let hub = Hub::new()?;
    let asked = format!("{OWNER}/{}", t.repo);
    let (model, file) = match hub.model_opt(&t.repo)? {
        Some(m) => {
            if m.repo != asked {
                eprintln!("{asked} is now {}", m.repo);
            }
            (m, t.file.clone())
        }
        // A bare name that is no repo may be a file of one: a model with several files, or a repo renamed since.
        None if t.file.is_none() => match hub.holding(&t.repo)? {
            Some((m, f)) => {
                eprintln!("{}.{EXT} is in {}", f, m.repo);
                (m, Some(f))
            }
            None => bail!(
                "{asked} is not on the channel, and no model there has a file `{}.{EXT}`",
                t.repo
            ),
        },
        None => bail!("{asked} is not on the channel"),
    };
    let revision = revision.unwrap_or(&model.revision).to_string();
    ensure!(
        revision
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.')),
        "`{revision}` is not a revision"
    );
    let weights = model.pick(file.as_deref())?;
    let want = weights
        .sha256
        .as_deref()
        .context("the channel publishes no sha256 for these weights: refusing to download blind")?;
    let dest = layout.path(stem(&weights.name))?;
    layout.create()?;
    // The run profile, at the same revision as the weights: checked before anything is downloaded.
    let profile = if model.profile {
        let v = hub.json(&resolve_url(&hub.base, &model.repo, &revision, PROFILE_FILE))?;
        check_profile(&v).with_context(|| format!("{}/{PROFILE_FILE}", model.repo))?;
        Some(v)
    } else {
        None
    };

    // Already there, byte for byte? Then there is nothing to download; only the profile may have changed.
    if dest.exists()
        && !force
        && let Some(mut p) = Provenance::of(layout, &dest)
        && p.sha256 == want
    {
        if p.profile != profile {
            p.profile = profile;
            p.revision = revision.clone();
            p.write(&layout.sidecar(&dest))?;
            println!(
                "{} is already here ({}): run profile updated",
                dest.display(),
                human(p.size)
            );
        } else {
            println!("{} is already here ({}): nothing to do", dest.display(), human(p.size));
        }
        return Ok(());
    }
    ensure_unused(&dest)?;

    let part = layout.part(&dest);
    let url = resolve_url(&hub.base, &model.repo, &revision, &weights.name);
    let total = weights.size;
    let have = part.metadata().map(|m| m.len()).unwrap_or(0);
    if have > total {
        fs::remove_file(&part).with_context(|| part.display().to_string())?;
    }
    let have = part.metadata().map(|m| m.len()).unwrap_or(0);
    eprintln!(
        "pulling {} ({}): {} at {}",
        model.repo,
        weights.name,
        human(total),
        &revision[..revision.len().min(12)]
    );
    if have > 0 {
        eprintln!("  resuming at {} of {}", human(have), human(total));
    }
    let mut progress = Progress::new(total, have);
    // The transfer is a loop of attempts, each one a `Range` from what is on disk: a 15 GB file over a home link
    // loses the connection sometimes, and the `.part` is what makes that a pause instead of a restart.
    let mut attempts = 0usize;
    let mut stalled = 0u32;
    loop {
        let have = part.metadata().map(|m| m.len()).unwrap_or(0);
        if have >= total {
            break;
        }
        attempts += 1;
        if attempts > 50 {
            bail!("50 attempts at {url}, {} of {} on disk", human(have), human(total));
        }
        match transfer(&hub, &url, &part, &mut progress) {
            Ok(()) => break,
            Err(e) => {
                let now = part.metadata().map(|m| m.len()).unwrap_or(0);
                if now > have {
                    // Progress was made: on a long download this is the normal case, not a failure.
                    stalled = 0;
                    eprintln!(
                        "\n  connection dropped at {} of {}: resuming ({e:#})",
                        human(now),
                        human(total)
                    );
                } else {
                    stalled += 1;
                    ensure!(
                        stalled < 3,
                        "three attempts in a row fetched nothing ({} of {}): {e:#}",
                        human(now),
                        human(total)
                    );
                    eprintln!("\n  {e:#}: retrying");
                }
                std::thread::sleep(Duration::from_secs(1 << stalled.min(4)));
            }
        }
    }
    progress.finish();

    // The hash is the whole point: the file only becomes a model once it is the file the catalogue described.
    let got = part.metadata().map(|m| m.len()).unwrap_or(0);
    ensure!(
        got == total,
        "{} is {} and the catalogue says {}: download incomplete",
        part.display(),
        human(got),
        human(total)
    );
    eprint!("  checking sha256 …");
    let actual = sha256_file(&part)?;
    if actual != want {
        let _ = fs::remove_file(&part);
        bail!(
            "sha256 mismatch: got {actual}, the channel publishes {want}; {} removed",
            part.display()
        );
    }
    eprintln!(" ok");
    fs::rename(&part, &dest).with_context(|| format!("move into place: {}", dest.display()))?;
    Provenance {
        repo: model.repo.clone(),
        file: weights.name.clone(),
        revision: revision.clone(),
        sha256: actual,
        size: total,
        pulled: iso_now(),
        profile,
    }
    .write(&layout.sidecar(&dest))?;
    println!("{} ({}): pulled", dest.display(), human(total));
    Ok(())
}

/// One attempt at the file: a `Range` from what is on disk, appended to the `.part`, with the progress display.
/// Returns when the connection says it is done; a dropped connection is the caller's to retry.
fn transfer(hub: &Hub, url: &str, part: &Path, progress: &mut Progress) -> Result<()> {
    let have = part.metadata().map(|m| m.len()).unwrap_or(0);
    let (status, mut body) = hub.get_file(url, have)?;
    match status {
        // A server that ignores `Range` sends the whole file: start over rather than append to a prefix.
        200 if have > 0 => {
            eprintln!("  the channel ignored the range: downloading from the start");
            let _ = fs::remove_file(part);
            progress.restart();
        }
        200 | 206 => {}
        // Nothing left to ask for: the part may already be complete, and the hash decides.
        416 => {
            eprintln!("  the channel has nothing past {}: checking what is here", human(have));
            return Ok(());
        }
        other => bail!(
            "GET {url}: HTTP {other}{}",
            match other {
                401 | 403 => " (the repository is private or gated: this CLI pulls public models only)",
                404 => " (no such file at that revision)",
                _ => "",
            }
        ),
    }
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(part)
        .with_context(|| part.display().to_string())?;
    let mut reader = body.as_reader();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = reader.read(&mut buf).context("read the download")?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])
            .with_context(|| format!("write {}", part.display()))?;
        progress.add(n as u64);
    }
    Ok(())
}

/// A one-line progress display on stderr, only when stderr is a terminal: a log stays readable.
struct Progress {
    total: u64,
    done: u64,
    started: Instant,
    at: Instant,
    shown: bool,
    tty: bool,
}

impl Progress {
    fn new(total: u64, done: u64) -> Self {
        let now = Instant::now();
        Self {
            total,
            done,
            started: now,
            at: now,
            shown: false,
            tty: std::io::stderr().is_terminal(),
        }
    }

    fn restart(&mut self) {
        self.done = 0;
        self.started = Instant::now();
    }

    fn add(&mut self, n: u64) {
        self.done += n;
        if !self.tty || self.at.elapsed() < Duration::from_millis(500) {
            return;
        }
        self.at = Instant::now();
        self.shown = true;
        let secs = self.started.elapsed().as_secs_f64().max(1e-3);
        let rate = self.done as f64 / secs;
        let eta = if rate > 1.0 {
            ((self.total.saturating_sub(self.done)) as f64 / rate) as u64
        } else {
            0
        };
        eprint!(
            "\r  {:>9} / {:<9} {:>3}%  {}/s  {}  ",
            human(self.done),
            human(self.total),
            self.done * 100 / self.total.max(1),
            human(rate as u64),
            clock(eta)
        );
        let _ = std::io::stderr().flush();
    }

    fn finish(&mut self) {
        if self.shown {
            eprintln!(
                "\r  {:>9} / {:<9} 100%  in {}          ",
                human(self.done),
                human(self.total),
                clock(self.started.elapsed().as_secs())
            );
        }
    }
}

fn clock(secs: u64) -> String {
    format!("{}m{:02}s", secs / 60, secs % 60)
}

/// `malleus remove <id>`: delete a model from the models directory.
pub fn remove(layout: &Layout, said: &str, yes: bool, force: bool) -> Result<()> {
    let file = match layout.path(said) {
        Ok(p) if p.exists() => p,
        _ => {
            // A file name with the extension, or a `.malleus` copied in under another name.
            let direct = PathBuf::from(said);
            ensure!(direct.is_file(), "no model `{said}` in {}", layout.dir().display());
            let canon = direct.canonicalize()?;
            let dir = layout.dir().canonicalize().unwrap_or_else(|_| layout.dir().into());
            ensure!(
                canon.starts_with(&dir),
                "{} is not inside the models directory {}",
                canon.display(),
                dir.display()
            );
            canon
        }
    };
    let size = file.metadata().map(|m| m.len()).unwrap_or(0);
    let prov = Provenance::of(layout, &file);
    // A file a server has open is refused whatever its provenance is: that is a hard no, not a confirmation.
    ensure_unused(&file)?;
    if prov.is_none() && !force {
        bail!(
            "{} was not pulled by malleus (no sidecar): it may be a file someone put here by hand. Pass --force to delete it anyway",
            file.display()
        );
    }
    if !yes {
        eprint!("delete {} ({})? [y/N] ", file.display(), human(size));
        let _ = std::io::stderr().flush();
        let mut answer = String::new();
        std::io::stdin().read_line(&mut answer)?;
        if !matches!(answer.trim(), "y" | "Y" | "yes") {
            bail!("not deleted");
        }
    }
    fs::remove_file(&file).with_context(|| file.display().to_string())?;
    let sidecar = layout.sidecar(&file);
    if sidecar.exists() {
        fs::remove_file(&sidecar).with_context(|| sidecar.display().to_string())?;
    }
    println!("{}: removed ({})", file.display(), human(size));
    Ok(())
}

/// `malleus show <id|file>`: what a model file is, from its header and from what `pull` recorded.
pub fn show(layout: &Layout, said: &str, json: bool) -> Result<()> {
    let file = match layout.path(said) {
        Ok(p) if p.exists() => p,
        _ => {
            let p = PathBuf::from(said);
            ensure!(p.is_file(), "no model `{said}` in {}", layout.dir().display());
            p
        }
    };
    let size = file.metadata()?.len();
    let prov = Provenance::of(layout, &file);
    let g = malleus_gguf::gguf::Gguf::open(&file)?;
    let family = g.malleus_arch().unwrap_or("unknown").to_string();
    let name = g.meta_str("general.name").unwrap_or("").to_string();
    let layout_version = g.meta_u64("malleus.layout_version").ok();
    let tensors = g.tensors().len();
    // The architecture's own numbers live in the checkpoint's config, which `convert` copies verbatim.
    let geometry = g
        .meta_str("malleus.hf_config")
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok())
        .and_then(|c| {
            let t = if c["text_config"].is_object() {
                c["text_config"].clone()
            } else {
                c.clone()
            };
            let num = |k: &str| t[k].as_u64();
            Some(format!(
                "{} layers, {} hidden, {}/{} heads, ctx {}",
                num("num_hidden_layers")?,
                num("hidden_size")?,
                num("num_key_value_heads")?,
                num("num_attention_heads")?,
                num("model_max_length").or_else(|| num("max_position_embeddings"))?
            ))
        });
    if json {
        let out = serde_json::json!({
            "file": file.display().to_string(),
            "size": size,
            "name": name,
            "family": family,
            "layout_version": layout_version,
            "tensors": tensors,
            "geometry": geometry,
            "provenance": prov,
        });
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(());
    }
    println!("{}", file.display());
    println!("  size        {}", human(size));
    println!("  name        {name}");
    println!("  family      {family}");
    if let Some(v) = layout_version {
        println!("  layout      {v}");
    }
    println!("  tensors     {tensors}");
    if let Some(g) = geometry {
        println!("  geometry    {g}");
    }
    match &prov {
        Some(p) => {
            println!("  origin      {} @ {}", p.repo, &p.revision[..p.revision.len().min(12)]);
            println!("  sha256      {}", p.sha256);
            println!("  pulled      {}", p.pulled);
        }
        None => println!("  origin      not pulled by malleus (no sidecar)"),
    }
    Ok(())
}

/// `malleus verify [<id>]`: hash a file and compare it with what is recorded, and with what the channel publishes.
pub fn verify(layout: &Layout, said: Option<&str>, remote: bool) -> Result<()> {
    let files = match said {
        Some(s) => {
            let p = layout.path(s)?;
            ensure!(p.exists(), "no model `{s}` in {}", layout.dir().display());
            vec![p]
        }
        None => layout.files()?,
    };
    ensure!(!files.is_empty(), "no model files in {}", layout.dir().display());
    let mut bad = 0usize;
    for file in files {
        let size = file.metadata()?.len();
        eprint!("{} ({}) … ", file.display(), human(size));
        let got = sha256_file(&file)?;
        let prov = Provenance::of(layout, &file);
        let mut ok = true;
        match &prov {
            Some(p) => {
                let same = p.sha256.eq_ignore_ascii_case(&got);
                ok &= same;
                println!(
                    "{} (recorded {})",
                    if same { "ok" } else { "MISMATCH" },
                    if same { "matches" } else { &p.sha256 }
                );
            }
            None => println!("{got} (no sidecar: nothing recorded to compare with)"),
        }
        if remote {
            // The repo and the file the sidecar recorded; a file copied in by hand is looked up by its own name.
            let (repo, name) = match &prov {
                Some(p) => (
                    p.repo.strip_prefix(&format!("{OWNER}/")).unwrap_or(&p.repo).to_string(),
                    stem(&p.file).to_string(),
                ),
                None => {
                    let id = file
                        .file_stem()
                        .map(|s| s.to_string_lossy().to_string())
                        .unwrap_or_default();
                    (id.clone(), id)
                }
            };
            let revision = prov.as_ref().map(|p| p.revision.clone());
            match Hub::new().and_then(|h| h.model(&repo)) {
                Ok(m) => {
                    let w = m.pick(Some(&name))?;
                    let want = w.sha256.clone().unwrap_or_default();
                    let at = revision.as_deref().unwrap_or(&m.revision);
                    let same = want.eq_ignore_ascii_case(&got);
                    if !same {
                        ok = false;
                        println!("  the channel's {want} at {} does not match", &at[..at.len().min(12)]);
                    }
                }
                Err(e) => println!("  the channel could not be read: {e:#}"),
            }
        }
        if !ok {
            bad += 1;
        }
    }
    ensure!(bad == 0, "{bad} file(s) do not match their recorded sha256");
    Ok(())
}

/// `malleus prune`: drop the `.part` files an interrupted download left behind.
pub fn prune(layout: &Layout) -> Result<()> {
    let rd = match fs::read_dir(layout.dir()) {
        Ok(rd) => rd,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            println!("nothing to prune in {}", layout.dir().display());
            return Ok(());
        }
        Err(e) => return Err(e).with_context(|| layout.dir().display().to_string()),
    };
    let mut freed = 0u64;
    let mut n = 0usize;
    for e in rd {
        let p = e?.path();
        let name = p.file_name().map(|s| s.to_string_lossy().to_string());
        let Some(name) = name else { continue };
        if !(name.ends_with(&format!(".{EXT}.part")) || name.ends_with(".part")) || !p.is_file() {
            continue;
        }
        let size = p.metadata().map(|m| m.len()).unwrap_or(0);
        fs::remove_file(&p).with_context(|| p.display().to_string())?;
        println!("{}: removed ({})", p.display(), human(size));
        freed += size;
        n += 1;
    }
    if n == 0 {
        println!("nothing to prune in {}", layout.dir().display());
    } else {
        println!("{n} partial file(s), {} freed", human(freed));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_directory_comes_from_the_flag_then_the_environment_then_xdg() {
        let flag = Path::new("/tmp/flag");
        assert_eq!(
            Layout::from_values(
                Some(flag),
                Some("/env".into()),
                Some("/xdg".into()),
                Some("/home".into())
            )
            .unwrap()
            .dir(),
            Path::new("/tmp/flag")
        );
        assert_eq!(
            Layout::from_values(None, Some("/env".into()), Some("/xdg".into()), Some("/home".into()))
                .unwrap()
                .dir(),
            Path::new("/env")
        );
        assert_eq!(
            Layout::from_values(None, None, Some("/xdg".into()), Some("/home".into()))
                .unwrap()
                .dir(),
            Path::new("/xdg/malleus/models")
        );
        assert_eq!(
            Layout::from_values(None, None, None, Some("/home/u".into()))
                .unwrap()
                .dir(),
            Path::new("/home/u/.local/share/malleus/models")
        );
        assert!(Layout::from_values(None, None, None, None).is_err());
        assert!(Layout::from_values(Some(Path::new("")), None, None, Some("/home".into())).is_err());
    }

    #[test]
    fn a_model_name_is_one_path_component() {
        assert_eq!(model_id("inkling-2-mini-mls4").unwrap(), "inkling-2-mini-mls4");
        assert_eq!(model_id("duckpage/inkling-2-mini-mls4").unwrap(), "inkling-2-mini-mls4");
        for bad in [
            "",
            ".",
            "..",
            "../etc/passwd",
            "/etc/passwd",
            "a/b",
            "duckpage/../../etc",
            "duckpage/",
            ".hidden",
            "a b",
            "a;rm",
            "a\\b",
            "a\0b",
        ] {
            assert!(model_id(bad).is_err(), "{bad:?} should be rejected");
        }
        // Only one owner prefix is stripped, and only ours.
        assert!(model_id("other/thing").is_err());
    }

    #[test]
    fn a_catalogued_file_is_a_plain_model_file() {
        assert!(catalog_file("inkling-2-mini-mls4.malleus").is_ok());
        for bad in [
            "../x.malleus",
            "a/b.malleus",
            "x.malleus.part",
            ".malleus",
            "x.bin",
            "x.malleus/../y",
        ] {
            assert!(catalog_file(bad).is_err(), "{bad:?} should be rejected");
        }
    }

    #[test]
    fn a_path_stays_inside_the_directory() {
        let l = Layout::from_values(None, Some("/m".into()), None, None).unwrap();
        assert_eq!(l.path("m1").unwrap(), Path::new("/m/m1.malleus"));
        assert!(l.path("../m1").is_err());
        assert!(l.path("/m1").is_err());
    }

    #[test]
    fn the_resolve_url_pins_the_revision() {
        assert_eq!(
            resolve_url("https://huggingface.co", "duckpage/m", "50d8651", "m.malleus"),
            "https://huggingface.co/duckpage/m/resolve/50d8651/m.malleus"
        );
    }

    #[test]
    fn the_catalogue_of_the_channel_is_read() {
        // The shape `/api/models?author=duckpage` answers with, trimmed to two models.
        let body = serde_json::json!([
            {"id": "duckpage/inkling-2-mini-mls4", "lastModified": "2026-11-28T20:09:38.000Z", "sha": "50d8651"},
            {"id": "someone/other", "lastModified": "2026-11-01T00:00:00.000Z", "sha": "beef"}
        ]);
        let list = body.as_array().unwrap();
        let mut out = Vec::new();
        for m in list {
            let repo = m["id"].as_str().unwrap();
            if !repo.starts_with(&format!("{OWNER}/")) {
                continue;
            }
            out.push(RemoteModel {
                repo: repo.to_string(),
                published: published_date(m["lastModified"].as_str()),
                revision: m["sha"].as_str().unwrap_or_default().to_string(),
                files: Vec::new(),
                profile: false,
            });
        }
        assert_eq!(out.len(), 1, "only our own repos are listed");
        assert_eq!(out[0].id(), "inkling-2-mini-mls4");
        assert_eq!(out[0].published, "2026-11-28");
    }

    #[test]
    fn the_weights_are_the_single_model_file() {
        let one = RemoteModel {
            repo: "duckpage/m".into(),
            published: String::new(),
            revision: "r".into(),
            files: vec![
                RemoteFile {
                    name: "README.md".into(),
                    size: 10,
                    sha256: None,
                },
                RemoteFile {
                    name: "m.malleus".into(),
                    size: 20,
                    sha256: Some("ab".into()),
                },
            ],
            profile: false,
        };
        assert_eq!(one.pick(None).unwrap().name, "m.malleus");
        assert_eq!(one.pick(Some("m")).unwrap().name, "m.malleus");
        assert!(one.pick(Some("other")).is_err());
        assert_eq!(one.pull_name(&one.files[1]), "m");
        let two = RemoteModel {
            files: vec![
                RemoteFile {
                    name: "a.malleus".into(),
                    size: 1,
                    sha256: None,
                },
                RemoteFile {
                    name: "b.malleus".into(),
                    size: 1,
                    sha256: None,
                },
            ],
            ..one
        };
        let err = two.pick(None).unwrap_err().to_string();
        assert!(err.contains("name one: m/a, m/b"), "unexpected: {err}");
        assert_eq!(two.pick(Some("b")).unwrap().name, "b.malleus");
        let none = RemoteModel {
            files: Vec::new(),
            ..two.clone()
        };
        assert!(none.pick(None).is_err());
    }

    #[test]
    fn a_name_is_a_model_and_maybe_one_of_its_files() {
        let t = |r: &str, f: Option<&str>| Target {
            repo: r.into(),
            file: f.map(Into::into),
        };
        assert_eq!(target("hy4-flash").unwrap(), t("hy4-flash", None));
        assert_eq!(target("duckpage/hy4-flash").unwrap(), t("hy4-flash", None));
        assert_eq!(
            target("hy4-flash/hy4-flash-mls423").unwrap(),
            t("hy4-flash", Some("hy4-flash-mls423"))
        );
        assert_eq!(
            target("duckpage/hy4-flash/hy4-flash-mls423.malleus").unwrap(),
            t("hy4-flash", Some("hy4-flash-mls423"))
        );
        for bad in ["a/b/c", "a/", "/a", "a/..", "../a", "other/x/y", "a/.malleus"] {
            assert!(target(bad).is_err(), "{bad:?} should be rejected");
        }
        assert_eq!(local_id("hy4-flash/hy4-flash-mls423").unwrap(), "hy4-flash-mls423");
        assert_eq!(local_id("qwen4-35b-a3b-mls4").unwrap(), "qwen4-35b-a3b-mls4");
        let l = Layout::from_values(None, Some("/m".into()), None, None).unwrap();
        assert_eq!(l.path("hy4-flash/x").unwrap(), Path::new("/m/x.malleus"));
    }

    #[test]
    fn a_renamed_repo_is_followed_inside_the_channel_only() {
        assert!(accepted_repo("m", "duckpage/m"));
        assert!(accepted_repo("hy4-flash-mls4", "duckpage/hy4-flash"));
        assert!(!accepted_repo("m", "someone/m"));
        assert!(!accepted_repo("m", "duckpage/../x"));
        assert!(!accepted_repo("m", "duckpage/a/b"));
    }

    #[test]
    fn a_profile_gives_the_section_of_the_gpu() {
        let dir = std::env::temp_dir().join(format!("malleus-profile-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let l = Layout::from_values(None, Some(dir.to_string_lossy().to_string()), None, None).unwrap();
        let file = l.path("m2").unwrap();
        let profile = serde_json::json!({
            "gfx1150": {"MALLEUS_SPEC_DRAFTS": "1"},
            "gfx1151": {"MALLEUS_SPEC_DRAFTS": 2, "MALLEUS_MOE_W4A4": false},
            "note": "measured 2026-12-05"
        });
        check_profile(&profile).unwrap();
        Provenance {
            repo: "duckpage/m2".into(),
            file: "m2.malleus".into(),
            revision: "r".into(),
            sha256: "cd".repeat(32),
            size: 1,
            pulled: iso_now(),
            profile: Some(profile),
        }
        .write(&l.sidecar(&file))
        .unwrap();
        let Profile { repo, vars: pairs } = profile_env(&file, "gfx1151").unwrap().unwrap();
        assert_eq!(repo, "duckpage/m2");
        assert!(pairs.contains(&("MALLEUS_SPEC_DRAFTS".into(), "2".into())));
        assert!(pairs.contains(&("MALLEUS_MOE_W4A4".into(), "0".into())));
        assert_eq!(profile_env(&file, "gfx1150").unwrap().unwrap().vars.len(), 1);
        assert!(profile_env(&file, "gfx90c").unwrap().is_none());
        assert!(profile_env(&l.path("none").unwrap(), "gfx1150").unwrap().is_none());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_profile_may_not_set_what_is_not_a_tuning_knob() {
        for bad in [
            serde_json::json!({"gfx1150": {"MALLEUS_MEM_IGNORE": "1"}}),
            serde_json::json!({"gfx1150": {"MALLEUS_API_KEY": "x"}}),
            serde_json::json!({"gfx1150": {"LD_PRELOAD": "/tmp/x.so"}}),
            serde_json::json!({"gfx1150": {"MALLEUS_CTX": "1048576"}}),
            serde_json::json!({"gfx1150": {"MALLEUS_SPEC_DRAFTS": ["1"]}}),
            serde_json::json!({"gfx1150": "MALLEUS_SPEC_DRAFTS=1"}),
            serde_json::json!(["gfx1150"]),
        ] {
            assert!(check_profile(&bad).is_err(), "{bad} must be refused");
        }
    }

    #[test]
    fn a_provenance_sidecar_round_trips() {
        let dir = std::env::temp_dir().join(format!("malleus-sidecar-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let l = Layout::from_values(None, Some(dir.to_string_lossy().to_string()), None, None).unwrap();
        let file = l.path("m1").unwrap();
        let p = Provenance {
            repo: "duckpage/m1".into(),
            file: "m1.malleus".into(),
            revision: "50d8651".into(),
            sha256: "ab".repeat(32),
            size: 42,
            pulled: iso_now(),
            profile: None,
        };
        p.write(&l.sidecar(&file)).unwrap();
        let back = Provenance::read(&l.sidecar(&file)).unwrap();
        assert_eq!(back.sha256, p.sha256);
        assert_eq!(back.size, 42);
        assert_eq!(Provenance::of(&l, &file).unwrap().revision, "50d8651");
        assert!(Provenance::of(&l, &l.path("nothing").unwrap()).is_none());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_open_model_cannot_be_replaced_or_deleted() {
        let dir = std::env::temp_dir().join(format!("malleus-lock-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let file = dir.join("m.malleus");
        fs::write(&file, b"x").unwrap();
        // What `serve` holds while it serves a model.
        let held = lock_shared(&file).unwrap();
        let err = ensure_unused(&file).unwrap_err().to_string();
        assert!(err.contains("in use"), "unexpected: {err}");
        drop(held);
        // And once the guard is gone the file is free again.
        ensure_unused(&file).unwrap();
        // A shared lock does not stop another reader: two serves can use the same file.
        let a = lock_shared(&file).unwrap();
        let _b = lock_shared(&file).unwrap();
        drop(a);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn sizes_and_dates_are_the_ones_the_project_writes() {
        assert_eq!(human(999), "999 B");
        assert_eq!(human(15_426_659_424), "15.4 GB");
        assert_eq!(iso8601(0), "1970-01-01T00:00:00Z");
        assert_eq!(iso8601(1_700_000_000), "2023-11-14T22:13:20Z");
        assert_eq!(published_date(Some("2026-11-28T20:09:38.000Z")), "2026-11-28");
        assert_eq!(published_date(None), "");
    }

    #[test]
    fn a_partial_download_is_not_a_model() {
        let dir = std::env::temp_dir().join(format!("malleus-part-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let l = Layout::from_values(None, Some(dir.to_string_lossy().to_string()), None, None).unwrap();
        fs::write(l.path("a").unwrap(), b"model").unwrap();
        let part = l.part(&l.path("b").unwrap());
        fs::write(&part, b"half").unwrap();
        let names: Vec<String> = l
            .files()
            .unwrap()
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().to_string())
            .collect();
        assert_eq!(names, vec!["a.malleus".to_string()]);
        prune(&l).unwrap();
        assert!(!part.exists());
        fs::remove_dir_all(&dir).unwrap();
    }
}
